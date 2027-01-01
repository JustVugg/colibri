"""Windows: a root certificate the store does not hold yet, asked of Windows (#3673, #3631).

The Python that runs colibri checks a server's certificate against the certificates in Windows'
store, and only those. Windows does not ship every root it trusts: it adds one the first time a
program that verifies through Windows itself (PowerShell, curl.exe, the system's services) meets
a chain that ends in it. On a machine where nothing had asked for Amazon's roots yet,
huggingface.co's chain failed in Python with "unable to get local issuer certificate", while
GitHub's, whose root install.ps1 had already brought in through PowerShell, went through.

install() puts an HTTPS handler in urllib's default opener, so every urllib.request.urlopen of
the process takes it. When a handshake fails because the chain stops short of a certificate in
the store, the handler takes the server's certificates from a second handshake that checks
nothing and sends nothing, and gives them to Windows' chain builder (CertGetCertificateChain).
That fetches what the store lacks the way Windows always does (a root through its update of
trusted roots, an intermediate from the address the certificate names) and says whether the
chain ends in a root Windows trusts for servers. Only then is the request tried again, checked
as before, with the certificates of that chain past the server's own added to what this
process trusts: Windows writes a root it fetched to the store, but a process that already read
the store does not see it (the next one does). Nothing here trusts a certificate Windows does not.
Each host is asked about once.
"""
import socket
import ssl
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request

# OpenSSL's verify results for a chain that stops short of a trusted root: the issuer of the
# last certificate is not in the store (20), the chain the server sent ends in a self-signed
# root the store does not hold (19), the issuer of a certificate is missing altogether (2)
MISSING_ISSUER = (2, 19, 20)

_asked = set()
_lock = threading.Lock()


def _server_certificates(host, port, timeout, connect=socket.create_connection):
    """The DER certificates the server presents (its own first), from a handshake that checks
    nothing; nothing is sent over it. The rest of the chain only where Python can tell it.
    connect makes the TCP connection, as the request's own would (the chat's page reader
    connects to public addresses only)."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    with connect((host, port), timeout=timeout) as raw:
        with context.wrap_socket(raw, server_hostname=host) as tls:
            leaf = tls.getpeercert(binary_form=True)
            chain = getattr(tls, "get_unverified_chain", None)   # Python 3.13: the intermediates too
            rest = [c for c in (chain() or [])[1:] if isinstance(c, bytes)] if chain is not None else []
            return [leaf] + rest


def _windows_chain(certificates):
    """The DER certificates past the server's own of the chain Windows' builder makes from these
    (the server's first), when it ends in a root Windows trusts for server authentication; a root
    or an intermediate it has to fetch, it fetches. [] when it does not, or cannot be asked."""
    import ctypes
    from ctypes import wintypes

    class EnhKeyUsage(ctypes.Structure):
        _fields_ = [("cUsageIdentifier", wintypes.DWORD),
                    ("rgpszUsageIdentifier", ctypes.POINTER(ctypes.c_char_p))]

    class UsageMatch(ctypes.Structure):
        _fields_ = [("dwType", wintypes.DWORD), ("Usage", EnhKeyUsage)]

    class ChainPara(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("RequestedUsage", UsageMatch)]

    class TrustStatus(ctypes.Structure):
        _fields_ = [("dwErrorStatus", wintypes.DWORD), ("dwInfoStatus", wintypes.DWORD)]

    class CertContext(ctypes.Structure):
        _fields_ = [("dwCertEncodingType", wintypes.DWORD), ("pbCertEncoded", ctypes.POINTER(ctypes.c_ubyte)),
                    ("cbCertEncoded", wintypes.DWORD)]

    class ChainElement(ctypes.Structure):     # the leading fields of CERT_CHAIN_ELEMENT
        _fields_ = [("cbSize", wintypes.DWORD), ("pCertContext", ctypes.POINTER(CertContext))]

    class SimpleChain(ctypes.Structure):      # ... of CERT_SIMPLE_CHAIN
        _fields_ = [("cbSize", wintypes.DWORD), ("TrustStatus", TrustStatus), ("cElement", wintypes.DWORD),
                    ("rgpElement", ctypes.POINTER(ctypes.POINTER(ChainElement)))]

    class ChainContext(ctypes.Structure):     # ... of CERT_CHAIN_CONTEXT
        _fields_ = [("cbSize", wintypes.DWORD), ("TrustStatus", TrustStatus), ("cChain", wintypes.DWORD),
                    ("rgpChain", ctypes.POINTER(ctypes.POINTER(SimpleChain)))]

    encoding = 0x00000001 | 0x00010000          # X509_ASN_ENCODING | PKCS_7_ASN_ENCODING
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    crypt32.CertCreateCertificateContext.argtypes = [wintypes.DWORD, ctypes.c_char_p, wintypes.DWORD]
    crypt32.CertCreateCertificateContext.restype = ctypes.c_void_p
    crypt32.CertFreeCertificateContext.argtypes = [ctypes.c_void_p]
    crypt32.CertOpenStore.argtypes = [ctypes.c_char_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    crypt32.CertOpenStore.restype = ctypes.c_void_p
    crypt32.CertAddEncodedCertificateToStore.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_char_p,
                                                         wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    crypt32.CertCloseStore.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    crypt32.CertGetCertificateChain.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.POINTER(ChainPara), wintypes.DWORD, ctypes.c_void_p,
                                                ctypes.POINTER(ctypes.POINTER(ChainContext))]
    crypt32.CertGetCertificateChain.restype = wintypes.BOOL
    crypt32.CertFreeCertificateChain.argtypes = [ctypes.POINTER(ChainContext)]

    leaf = certificates[0]
    context = crypt32.CertCreateCertificateContext(encoding, leaf, len(leaf))
    if not context:
        return []
    extra = None
    try:
        if len(certificates) > 1:   # the intermediates the server sent, where Python could tell them
            extra = crypt32.CertOpenStore(b"Memory", 0, None, 0, None)   # sz_CERT_STORE_PROV_MEMORY
            for der in certificates[1:]:
                if extra:
                    crypt32.CertAddEncodedCertificateToStore(extra, encoding, der, len(der), 4, None)   # ADD_ALWAYS
        server_auth = (ctypes.c_char_p * 1)(b"1.3.6.1.5.5.7.3.1")   # szOID_PKIX_KP_SERVER_AUTH
        para = ChainPara()
        para.cbSize = ctypes.sizeof(ChainPara)
        para.RequestedUsage.dwType = 0                              # USAGE_MATCH_TYPE_AND
        para.RequestedUsage.Usage.cUsageIdentifier = 1
        para.RequestedUsage.Usage.rgpszUsageIdentifier = server_auth
        chain = ctypes.POINTER(ChainContext)()
        if not crypt32.CertGetCertificateChain(None, context, None, extra, ctypes.byref(para), 0, None,
                                               ctypes.byref(chain)):
            return []
        try:
            if chain.contents.TrustStatus.dwErrorStatus != 0:      # CERT_TRUST_NO_ERROR, or not trusted
                return []
            found = []
            for c in range(chain.contents.cChain):
                simple = chain.contents.rgpChain[c].contents
                for e in range(simple.cElement):
                    cert = simple.rgpElement[e].contents.pCertContext.contents
                    found.append(ctypes.string_at(cert.pbCertEncoded, cert.cbCertEncoded))
            return found[1:]
        finally:
            crypt32.CertFreeCertificateChain(chain)
    finally:
        if extra:
            crypt32.CertCloseStore(extra, 0)
        crypt32.CertFreeCertificateContext(context)


def ask_windows(host, port=443, timeout=20, connect=socket.create_connection):
    """Once per host and port: Windows builds the chain of the server's certificate, fetching what
    its store lacks; the certificates past the server's own when it ends in a root Windows trusts,
    else []."""
    if sys.platform != "win32" or not host:   # no name: create_connection would take this machine
        return []
    with _lock:
        if (host, port) in _asked:
            return []
        _asked.add((host, port))
    try:
        return _windows_chain(_server_certificates(host, port, timeout, connect))
    except Exception:   # noqa: BLE001 - whatever goes wrong, the request's own error stands, nothing retried
        return []


def missing_issuer(error):
    """Whether a urlopen error is a chain that stops short of a certificate in the store."""
    reason = getattr(error, "reason", error)
    return isinstance(reason, ssl.SSLCertVerificationError) and reason.verify_code in MISSING_ISSUER


def _ask_timeout(req, cap=20):
    """The question's connection waits as long as the request would, at most cap seconds."""
    timeout = getattr(req, "timeout", None)
    return min(timeout, cap) if isinstance(timeout, (int, float)) and timeout > 0 else cap


def open_asking_windows(handler, req, open_once, connect=socket.create_connection):
    """open_once(req), an HTTPS handler's own open; on a chain that stops short of the store,
    Windows is asked (its connection made with connect) and, when it trusts the chain, the request
    is opened again with that chain's certificates past the server's own in the handler's context
    (the context its connections share; Python 3.12 makes it once, when the handler is made)."""
    try:
        return open_once(req)
    except urllib.error.URLError as error:
        # through a proxy (a CONNECT tunnel) nothing is asked: the question's own connection would
        # go to the site directly, around the proxy the user set
        if not missing_issuer(error) or getattr(req, "_tunnel_host", None):
            raise
        split = urllib.parse.urlsplit(req.full_url)
        found = ask_windows(split.hostname, split.port or 443, timeout=_ask_timeout(req), connect=connect)
        if not found:
            raise
    if handler._context is None:   # before Python 3.12 urllib made a context a connection
        handler._context = ssl._create_default_https_context()
    for der in found:
        handler._context.load_verify_locations(cadata=der)
    return open_once(req)


class AskWindowsHTTPSHandler(urllib.request.HTTPSHandler):
    """urllib's HTTPS, tried again after Windows has built a chain the store lacked
    (open_asking_windows). Redirects go through https_open again, so a download's other host is
    asked as well."""

    def https_open(self, req):
        return open_asking_windows(self, req, super().https_open)


_installed = False


def install():
    """Windows only: the handler above in urllib's default opener, for urllib.request.urlopen."""
    global _installed
    if sys.platform != "win32" or _installed:
        return
    _installed = True
    urllib.request.install_opener(urllib.request.build_opener(AskWindowsHTTPSHandler))
