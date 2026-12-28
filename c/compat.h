/* compat.h — shim di portabilita' per piattaforme non-Linux (oggi: macOS / Apple Silicon,
 * Windows 11 x86-64 via MinGW-w64).
 * Regola: ogni differenza di piattaforma vive QUI; i .c restano puliti.
 *
 * Storicamente su Linux questo header era un NO-OP totale (solo shim per le altre
 * piattaforme). Non lo e' piu': coli_stdin_readable() definisce anche il ramo POSIX,
 * perche' un helper *portabile* deve esistere su tutte le piattaforme -- altrimenti i
 * .c dovrebbero avere il proprio #ifdef, che e' esattamente cio' che la regola vieta.
 * Resta vero che il percorso Linux non e' alterato: nulla viene ridefinito, e la
 * funzione e' static inline, quindi un TU che non la chiama non paga nulla. */
#ifndef COMPAT_H
#define COMPAT_H

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>   /* getenv / _putenv_s, used by the Windows env shims */
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <fcntl.h>
#include <unistd.h>
#include <sys/types.h>

/* --- posix_fadvise: assente su macOS ---
 * WILLNEED -> F_RDADVISE (readahead esplicito: stessa semantica).
 * DONTNEED -> no-op: XNU non espone un drop mirato per-range; la sua unified
 *             buffer cache si autoregola sotto pressione. Il motore usa DONTNEED
 *             solo come consiglio, quindi ignorarlo e' corretto (e su una macchina
 *             con molta RAM tenere le pagine e' proprio cio' che si vuole). */
#ifndef POSIX_FADV_NORMAL
#define POSIX_FADV_NORMAL      0
#define POSIX_FADV_RANDOM      1
#define POSIX_FADV_SEQUENTIAL  2
#define POSIX_FADV_WILLNEED    3
#define POSIX_FADV_DONTNEED    4
#define POSIX_FADV_NOREUSE     5
#endif
static inline int compat_fadvise(int fd, off_t off, off_t len, int advice){
    if(advice==POSIX_FADV_WILLNEED){
        struct radvisory ra;
        ra.ra_offset = off;
        ra.ra_count  = (int)(len>0x7FFFFFFF ? 0x7FFFFFFF : len);
        return fcntl(fd, F_RDADVISE, &ra)<0 ? -1 : 0;
    }
    return 0;
}
#define posix_fadvise compat_fadvise

/* --- O_DIRECT: assente su macOS ---
 * L'equivalente e' F_NOCACHE sul fd (bypass della unified buffer cache).
 * compat_open_direct() apre il fd "gemello" senza cache, come il twin O_DIRECT
 * di st.h. Le pread allineate a 4K del chiamante restano valide: F_NOCACHE non
 * impone vincoli di allineamento. */
static inline int compat_open_direct(const char *path){
    int fd = open(path, O_RDONLY);
    if(fd>=0) fcntl(fd, F_NOCACHE, 1);
    return fd;
}
#endif /* __APPLE__ */

/* ===================================================================
 * Windows 11 x86-64 (MinGW-w64 / MSYS2)
 * ===================================================================
 * pread         -> compat_pread  (ReadFile + OVERLAPPED su raw handle:
 *                                  thread-safe, 64-bit offset, no CRT
 *                                  text-mode translation — NEVER use
 *                                  _read/_lseeki64 which are racy AND
 *                                  corrupt 0x0A bytes in binary files).
 * posix_fadvise -> bounded background WILLNEED; other advice is a no-op.
 * mlock         -> compat_mlock  (VirtualLock + crescita working set).
 * posix_memalign->_aligned_malloc(free must be compat_aligned_free).
 * rename        -> compat_rename (MoveFileEx MOVEFILE_REPLACE_EXISTING;
 *                                  CRT rename fails EEXIST if dest exists,
 *                                  breaking stats atomic-write every turn).
 * meminfo       -> compat_meminfo (GlobalMemoryStatusEx: ullTotalPhys,
 *                                  ullAvailPhys — approx MemAvailable).
 * getpid        -> _getpid
 * =================================================================== */
#ifdef _WIN32

/* Belt-and-braces: 64-bit off_t mandatory — model is 370 GB, every pread
 * region can exceed 2 GB. 32-bit off_t silently wraps >4 GB offsets into the
 * first 4 GB → reads wrong weight bytes → silent token corruption. */
#if !defined(_FILE_OFFSET_BITS) || _FILE_OFFSET_BITS < 64
#error "_FILE_OFFSET_BITS=64 required on Windows (add -D_FILE_OFFSET_BITS=64 to CFLAGS)"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <direct.h>   /* _mkdir (for the mkdtemp shim below) */
#include <process.h>
#include <malloc.h>
#include <fcntl.h>
#include <errno.h>

/* --- O_BINARY: belt-and-braces vs CRT text-mode (0x0A byte corruption) --- */
#ifndef O_BINARY
#define O_BINARY 0x8000
#endif
/* All open() calls for model data must use binary mode.  The compat_pread
 * wrapper already bypasses CRT via ReadFile on the raw OS handle, so this
 * is defense-in-depth: if anyone adds a future CRT-based read path, O_BINARY
 * prevents 0x0A bytes from being silently translated to \r\n. */
#define COMPAT_O_RDONLY (O_RDONLY | O_BINARY)
#define COMPAT_O_BINARY O_BINARY

/* WILLNEED schedules bounded background prefetch, including for ordinary
 * synchronous CRT file handles. Supplying OVERLAPPED to ReadFile alone does
 * not make such handles asynchronous. The worker owns a duplicate handle and
 * prefetches a read-only mapping without a throwaway copy of the expert.
 * DONTNEED remains advisory/no-op: Windows manages standby pages itself. */
#ifndef POSIX_FADV_NORMAL
#define POSIX_FADV_NORMAL      0
#define POSIX_FADV_RANDOM      1
#define POSIX_FADV_SEQUENTIAL  2
#define POSIX_FADV_WILLNEED    3
#define POSIX_FADV_DONTNEED    4
#define POSIX_FADV_NOREUSE     5
#endif
#include "compat_prefetch_win.h"
static inline int compat_fadvise(int fd, off_t off, off_t len, int advice){
    return advice == POSIX_FADV_WILLNEED ? compat_prefetch_file(fd, off, len) : 0;
}
#define posix_fadvise compat_fadvise

/* --- pread -> ReadFile + OVERLAPPED su raw OS handle ---
 * Thread-safe (no shared seek position). Gestisce offset >4 GB e chunking
 * per letture >2 GB (anche se i tensori individuali sono nell'ordine dei
 * MB-centinaia di MB, il wrapper e' robusto per ogni taglia). */
/* Ultimo GetLastError() di una ReadFile fallita, per thread: il chiamante
 * (pread_full in glm.c) lo stampa accanto a strerror. Senza questo, OGNI
 * fallimento Windows collassa in "EIO -> Input/output error" e la diagnosi
 * dal campo diventa un tirare a indovinare (#307: tre giri di ipotesi tra
 * tre persone perche' il codice vero non compariva da nessuna parte). */
static __thread DWORD compat_pread_lasterr __attribute__((unused));
/* A descriptor from compat_open_overlapped() is opened for overlapped I/O, so
 * that the reads of several threads on it are in flight together: a synchronous
 * handle takes them one at a time, whatever the thread count. A read on such a
 * handle may return before it is done, and is then waited for on an event that
 * belongs to this call -- the file handle itself is signalled by every thread's
 * completions. On a synchronous handle the event is set and never needed. */
/* Cap each Windows ReadFile transfer to 16 MiB (4 KiB-aligned for O_DIRECT /
 * FILE_FLAG_NO_BUFFERING). Single OVERLAPPED ReadFile transfers > 256 MiB
 * (e.g. 883 MiB - 1.2 GiB embed/lm_head tensors) lock massive MDLs and wedge
 * Realtek 2.5GbE RTL8125B RX DMA on shared chipset PCIe switches (AMD X670E
 * Promontory21), whereas 16 MiB chunks sustain full ~5.1 GB/s NVMe throughput
 * with zero NIC packet drops. */
#ifndef COMPAT_WIN_READ_CHUNK
#define COMPAT_WIN_READ_CHUNK (16u << 20)
#endif
static inline ssize_t compat_pread(int fd, void *buf, size_t n, off_t off){
    intptr_t osfh = _get_osfhandle(fd);
    if(osfh == -1 || osfh == -2){ errno = EBADF; return -1; }
    HANDLE h = (HANDLE)osfh;
    HANDLE done = CreateEventA(NULL, TRUE, FALSE, NULL);
    if(!done){ compat_pread_lasterr = GetLastError(); errno = EIO; return -1; }
    size_t total = 0;
    while(total < n){
        size_t chunk = n - total;
        DWORD chunk32 = (chunk > COMPAT_WIN_READ_CHUNK) ? (DWORD)COMPAT_WIN_READ_CHUNK : (DWORD)chunk;
        ResetEvent(done);
        OVERLAPPED ov = {0};
        ov.Offset     = (DWORD)( (off + (off_t)total)        & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(((off + (off_t)total) >> 32) & 0xFFFFFFFFULL);
        ov.hEvent     = done;
        DWORD rd = 0;
        BOOL ok = ReadFile(h, (char*)buf + total, chunk32, &rd, &ov);
        if(!ok && GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(h, &ov, &rd, TRUE);
        if(!ok){
            DWORD err = GetLastError();
            if(err == ERROR_HANDLE_EOF) break;  /* past EOF → return bytes read (0 if none, matching POSIX pread) */
            compat_pread_lasterr = err;         /* preserva il codice VERO per il report (#307) */
            if(err == ERROR_INVALID_HANDLE || err == ERROR_INVALID_FUNCTION) errno = EBADF;
            else errno = EIO;
            CloseHandle(done);
            return -1;
        }
        total += rd;
        if(rd == 0 || rd < chunk32) break;  /* EOF or partial (file truncated) */
    }
    CloseHandle(done);
    return (ssize_t)total;
}
#define pread(fd,buf,n,off) compat_pread(fd,buf,n,off)

/* --- mlock -> VirtualLock con crescita del working set ---
 * VirtualLock fallisce oltre il working set MINIMO del processo (default ~qualche
 * centinaio di KB): prima si allarga il working set di len + margine, poi si blocca.
 * Best effort come mlock su Linux: -1 su fallimento, il chiamante decide (pin_wire
 * lo tratta come non-fatale). SeIncreaseWorkingSetPrivilege e' concesso agli utenti
 * standard di default. */
static inline int compat_mlock(const void *addr, size_t len){
    HANDLE p = GetCurrentProcess();
    SIZE_T mn = 0, mx = 0;
    if(GetProcessWorkingSetSize(p, &mn, &mx)){
        SIZE_T need = len + (SIZE_T)(1u<<20);
        SetProcessWorkingSetSize(p, mn + need, mx + need);   /* best effort */
    }
    return VirtualLock((LPVOID)addr, len) ? 0 : -1;
}
static inline int compat_munlock(const void *addr, size_t len){
    return VirtualUnlock((LPVOID)addr, len) ? 0 : -1;
}

/* --- posix_memalign -> _aligned_malloc ---
 * ATTN: memoria allocata con _aligned_malloc DEVE essere liberata con
 * _aligned_free, NON con free(). Vedi compat_aligned_free sotto.
 * Audit: l'unico sito che libera memoria aligned e' free(s->slab) in
 * glm.c:892 (cambiato in compat_aligned_free). s->fslab usa falloc()
 * (malloc semplice) -> il suo free() resta plain. */
#ifndef ENOMEM
#define ENOMEM 12
#endif
static inline int compat_posix_memalign(void **memptr, size_t alignment, size_t size){
    if(alignment < sizeof(void*)) alignment = sizeof(void*);
    *memptr = _aligned_malloc(size, alignment);
    return *memptr ? 0 : ENOMEM;
}
#define posix_memalign(memptr,alignment,size) compat_posix_memalign(memptr,alignment,size)

/* matching free per memoria aligned di _aligned_malloc */
#define compat_aligned_free _aligned_free

/* --- meminfo: GlobalMemoryStatusEx ---
 * ullAvailPhys ~ MemAvailable di Linux (include standby/free/zero pages —
 * pagine recuperabili senza swap), MA limitata da ullAvailPageFile, il commit
 * ancora concedibile: e' quello che decide se il prossimo malloc riesce, come
 * in compat_meminfo_gb (#1375), che ha la stessa formula. Guida la telemetria
 * (telemetry.h); i budget passano da compat_meminfo_gb. Con la sola RAM fisica
 * una macchina il cui commit e' quasi esaurito (un pagefile piccolo, una VM che
 * ha prenotato la sua RAM) dimensionava una cache che Windows poi rifiutava.
 *
 * Il commit concedibile pero' non e' solo quello di adesso: un pagefile che
 * Windows gestisce ("?:\pagefile.sys", o dimensioni "0 0") cresce quando il
 * commit finisce, fino a 3 volte la RAM (4 GiB almeno) e un ottavo del suo
 * volume; uno impostato fino al suo massimo; ciascuno entro lo spazio libero
 * del volume meno un decimo. compat_commit_growth: quanto possono ancora
 * crescere. Su una GPU integrata AMD sotto Windows il driver addebita al
 * commit la memoria della scheda, anche quella della riserva del BIOS: un
 * Radeon 8060S con 44.6 GB di esperti in VRAM lasciava 1.3 GB di commit con
 * 42.9 GB di RAM libera e un pagefile da 17.5 GB che poteva crescere, e la
 * cache e il pool degli esperti restavano a zero (gli esperti dal disco).
 * Letto al piu' una volta ogni due secondi (registro e directory). */
#include <wchar.h>
static inline unsigned long long compat_commit_growth(unsigned long long ram_total){
    static unsigned long long last_ms, last;
    const unsigned long long t = GetTickCount64();
    if(last_ms && t - last_ms < 2000) return last;
    /* the wide call: RegGetValueA refuses REG_MULTI_SZ (ERROR_UNSUPPORTED_TYPE) */
    typedef LONG (WINAPI *RegGetW)(HKEY, LPCWSTR, LPCWSTR, DWORD, LPDWORD, PVOID, LPDWORD);
    unsigned long long grow = 0;
    HMODULE m = LoadLibraryA("advapi32.dll");
    RegGetW get = m ? (RegGetW)(void *)GetProcAddress(m, "RegGetValueW") : NULL;
    const wchar_t *key = L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management";
    wchar_t buf[1024]; DWORD bytes = (DWORD)(sizeof(buf) - 2 * sizeof(wchar_t));
    memset(buf, 0, sizeof buf);
    /* a list of strings as Windows writes it, or one string (REG_SZ: a Z2 Mini G1a's Windows 11) */
    if(get && get(HKEY_LOCAL_MACHINE, key, L"PagingFiles", 0x00000020 | 0x00000002 /* RRF_RT_REG_MULTI_SZ | RRF_RT_REG_SZ */,
                  NULL, buf, &bytes) == ERROR_SUCCESS){
        const size_t nw = bytes / sizeof(wchar_t);
        buf[nw < 1022 ? nw : 1022] = 0; buf[1023] = 0;
        wchar_t sysdrive[8] = L"C:";
        GetEnvironmentVariableW(L"SystemDrive", sysdrive, 8);
        for(const wchar_t *e = buf; *e; e += wcslen(e) + 1){
            /* "<path> [<initial MB> <maximum MB>]" */
            wchar_t path[MAX_PATH]; unsigned long long init_mb = 0, max_mb = 0;
            const wchar_t *sp = wcschr(e, L' ');
            size_t n = sp ? (size_t)(sp - e) : wcslen(e);
            if(n < 3 || n >= MAX_PATH) continue;
            memcpy(path, e, n * sizeof(wchar_t)); path[n] = 0;
            if(sp) swscanf(sp, L"%llu %llu", &init_mb, &max_mb);
            const int managed = path[0] == L'?' || (init_mb == 0 && max_mb == 0);
            if(path[0] == L'?') path[0] = sysdrive[0];
            if(path[1] != L':') continue;
            wchar_t root[4] = {path[0], L':', L'\\', 0};
            ULARGE_INTEGER fb, tb;
            if(!GetDiskFreeSpaceExW(root, &fb, &tb, NULL)) continue;
            /* its size now, from its directory entry (the file itself is Windows' own) */
            unsigned long long now = 0;
            WIN32_FIND_DATAW fd;
            HANDLE h = FindFirstFileW(path, &fd);
            if(h != INVALID_HANDLE_VALUE){ now = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow; FindClose(h); }
            unsigned long long most = managed ? 3ULL * ram_total : max_mb << 20;
            if(managed && most < (4ULL << 30)) most = 4ULL << 30;
            if(managed && most > tb.QuadPart / 8) most = tb.QuadPart / 8;
            const unsigned long long keep = tb.QuadPart / 10, room = fb.QuadPart > keep ? fb.QuadPart - keep : 0;
            const unsigned long long g = most > now ? most - now : 0;
            grow += g < room ? g : room;
        }
    }
    if(m) FreeLibrary(m);
    last_ms = t; last = grow;
    return grow;
}
static inline void compat_meminfo(double *total_gb, double *avail_gb){
    MEMORYSTATUSEX msx = {0};
    msx.dwLength = sizeof(msx);
    if(GlobalMemoryStatusEx(&msx)){
        double phys = (double)msx.ullAvailPhys / 1e9;
        double commit = (double)(msx.ullAvailPageFile + compat_commit_growth(msx.ullTotalPhys)) / 1e9;
        *total_gb = (double)msx.ullTotalPhys / 1e9;
        *avail_gb = commit > 0 && commit < phys ? commit : phys;
    } else {
        *total_gb = 0; *avail_gb = 0;
    }
}

/* --- rename -> MoveFileEx (CRT rename EEXIST se destinazione esiste) ---
 * stats_dump_q chiama rename(tmp, path) OGNI turno di serve: dopo il primo
 * write il file esiste gia', e CRT rename fallisce silenziosamente,
 * affamando la pipeline REPIN/heat/PIN del suo segnale persistente. */
static inline int compat_rename(const char *old, const char *new){
    return MoveFileExA(old, new, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
}
#define rename(old,new) compat_rename(old,new)

/* --- getpid -> _getpid --- */
#define getpid() _getpid()

/* --- rss_gb: getrusage -> GetProcessMemoryInfo ---
 * ru_maxrss in KB (come Linux): rss_gb() divide per 1e6 → GB corretti. */
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "psapi.lib")   /* MSVC: link psapi; MinGW/GCC uses -lpsapi */
#endif
struct rusage { long ru_maxrss; };
#define RUSAGE_SELF 0
static inline int getrusage(int who, struct rusage *r){
    (void)who;
    PROCESS_MEMORY_COUNTERS_EX pmc = {0};
    pmc.cb = sizeof(pmc);
    if(GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))){
        r->ru_maxrss = (long)(pmc.PeakWorkingSetSize / 1024);  /* ru_maxrss = peak, not current */
        return 0;
    }
    r->ru_maxrss = 0; return -1;
}

/* --- getline -> compat_getline (fgets + realloc) --- */
#include <sys/types.h>  /* ssize_t */
static inline ssize_t compat_getline(char **lineptr, size_t *n, FILE *stream){
    if(!lineptr || !n || !stream){ errno = EINVAL; return -1; }
    if(!*lineptr || !*n){ *n = 128; free(*lineptr); *lineptr = malloc(*n); if(!*lineptr) return -1; }
    size_t pos = 0; int c;
    while((c = fgetc(stream)) != EOF){
        if(pos + 1 >= *n){ size_t nn = *n * 2; char *np = realloc(*lineptr, nn); if(!np) return -1; *lineptr = np; *n = nn; }
        (*lineptr)[pos++] = (char)c;
        if(c == '\n') break;
    }
    if(pos == 0) return -1;
    (*lineptr)[pos] = '\0';
    return (ssize_t)pos;
}
#define getline(lineptr,n,stream) compat_getline(lineptr,n,stream)

/* --- O_DIRECT -> FILE_FLAG_NO_BUFFERING ---
 * Apre il fd "gemello" senza cache del file system, come il twin O_DIRECT di
 * st.h su Linux e F_NOCACHE su macOS. Stesso contratto: offset, lunghezza e
 * buffer del chiamante devono essere allineati a 4K (gli slab expert usano
 * posix_memalign(4096) e il percorso DIRECT=1 del motore allinea gia' offset
 * e len); richieste non allineate falliscono con -1, mai dati corrotti.
 * Il fd si usa con la normale pread() (compat_pread -> ReadFile+OVERLAPPED). */
/* compat_pread owns a separate completion event per call. The shared direct
 * descriptor must be overlapped too, otherwise Windows serializes its reads. */
static inline int compat_open_direct(const char *path){
    HANDLE h = CreateFileA(path, GENERIC_READ,
                           FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if(h == INVALID_HANDLE_VALUE) return -1;
    int fd = _open_osfhandle((intptr_t)h, _O_RDONLY|_O_BINARY);
    if(fd < 0){ CloseHandle(h); return -1; }
    return fd;
}

/* --- compat_open_overlapped: a second descriptor for the reads that run together ---
 * The CRT's open() gives a synchronous handle, which serves one read at a time
 * whatever the thread count. A reader that finds a file's first descriptor
 * taken reads through this one instead (st.h, st_shard_enter): opened with
 * FILE_FLAG_OVERLAPPED, it lets any number of reads be in flight. -1 when it
 * cannot be opened; the caller then keeps the one descriptor it has. */
static inline int compat_open_overlapped_win(const char *path){
    HANDLE h = CreateFileA(path, GENERIC_READ,
                           FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
    if(h == INVALID_HANDLE_VALUE) return -1;
    int fd = _open_osfhandle((intptr_t)h, _O_RDONLY|_O_BINARY);
    if(fd < 0){ CloseHandle(h); return -1; }
    return fd;
}
#define compat_open_overlapped(path) compat_open_overlapped_win(path)

/* --- dimensione file da fd: GetFileSizeEx ---
 * La lseek(SEEK_END) del CRT ritorna -1 sui fd NO_BUFFERING (misurato su
 * UCRT): la dimensione si chiede direttamente al kernel. Funziona su
 * qualsiasi fd (buffered o direct). -1 su errore. */
static inline off_t compat_fsize(int fd){
    intptr_t osfh = _get_osfhandle(fd);
    if(osfh == -1 || osfh == -2) return -1;
    LARGE_INTEGER li;
    if(!GetFileSizeEx((HANDLE)osfh, &li)) return -1;
    return (off_t)li.QuadPart;
}

/* --- setenv / unsetenv (assenti su Windows) ---
 *
 * A Windows process carries TWO views of its environment and they are not the
 * same object: the Win32 environment block, which child processes inherit, and
 * the CRT's own copy, which getenv() reads and which is populated once at
 * startup. SetEnvironmentVariableA writes the first and leaves the second
 * alone, so a setenv() followed by getenv() in the same process used to return
 * the stale value -- silently, which is the worst way to not support
 * something. Six test files had grown a private _putenv_s helper around it
 * (#1416, #1417, #1420).
 *
 * _putenv_s writes the CRT copy AND keeps the Win32 block in sync, so both
 * views agree. SetEnvironmentVariableA is kept alongside it so that a CRT that
 * ever stopped syncing could not quietly break the inheritance the engine
 * relies on (omp_tune.h's re-exec, inkling's OMP variables): the two calls
 * write the same value to the two views, which is the invariant that matters.
 *
 * One difference from POSIX remains, and cannot be removed: the Windows CRT
 * has no representation for a variable whose value is the empty string, so
 * setenv(name, "", 1) REMOVES the variable instead of defining it empty. Code
 * that distinguishes "" from unset must not rely on it. */
static inline int compat_setenv(const char *name, const char *value, int overwrite){
    if(!overwrite && getenv(name)) return 0;
    int rc = _putenv_s(name, value ? value : "");
    SetEnvironmentVariableA(name, (value && *value) ? value : NULL);
    return rc == 0 ? 0 : -1;
}
#define setenv(name,value,overwrite) compat_setenv(name,value,overwrite)

static inline int compat_unsetenv(const char *name){
    int rc = _putenv_s(name, "");          /* empty value == remove, on Windows */
    SetEnvironmentVariableA(name, NULL);
    return rc == 0 ? 0 : -1;
}
#define unsetenv(name) compat_unsetenv(name)

/* --- getenv_utf8: read an env var as UTF-8, not through the ANSI codepage ---
 * Plain getenv()/_environ are populated by the CRT from the ANSI-codepage view
 * of the process environment block, not UTF-8. A parent that hands the child a
 * Unicode value via CreateProcessW's wide env block (e.g. Python's subprocess
 * module, which coli uses to pass the chat prompt) round-trips correctly only
 * through GetEnvironmentVariableW; going through narrow getenv() re-encodes it
 * via CP_ACP first, so any non-ASCII prompt text (Cyrillic, CJK, ...) comes out
 * corrupted before the byte-level tokenizer ever sees it. Read the wide value
 * directly and convert straight to UTF-8, bypassing the ANSI codepage entirely.
 * Returned buffer is intentionally leaked: called a handful of times at
 * startup, lives for the process. */
static inline const char *compat_getenv_utf8(const char *name){
    wchar_t wname[64];
    if(MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, 64) <= 0) return getenv(name);
    DWORD need = GetEnvironmentVariableW(wname, NULL, 0);
    if(!need) return NULL;
    wchar_t *wval = (wchar_t*)malloc(need * sizeof(wchar_t));
    if(!wval) return NULL;
    GetEnvironmentVariableW(wname, wval, need);
    int blen = WideCharToMultiByte(CP_UTF8, 0, wval, -1, NULL, 0, NULL, NULL);
    char *val = blen>0 ? (char*)malloc((size_t)blen) : NULL;
    if(val) WideCharToMultiByte(CP_UTF8, 0, wval, -1, val, blen, NULL, NULL);
    free(wval);
    return val;
}
#define getenv_utf8(name) compat_getenv_utf8(name)

/* --- mkdtemp -> _mktemp + _mkdir (POSIX mkdtemp assente su Windows) ---
 * Test binaries (test_stops.c) create a scratch dir in the CWD via a
 * "name_XXXXXX" template; POSIX mkdtemp fills the X's and mkdirs 0700. The
 * Windows CRT has _mktemp (in-place, same XXXXXX contract) so we compose it.
 * Returns the template pointer on success, NULL on failure — matching POSIX. */
static inline char *compat_mkdtemp(char *tmpl){
    if(!tmpl) return NULL;
    if(!_mktemp(tmpl)) return NULL;       /* fills the trailing X's in place */
    if(_mkdir(tmpl) != 0) return NULL;    /* EEXIST is impossible post-_mktemp */
    return tmpl;
}
#define mkdtemp(tmpl) compat_mkdtemp(tmpl)

#endif /* _WIN32 */

#ifndef getenv_utf8
#define getenv_utf8(name) getenv(name)
#endif

/* --- compat_aligned_free su piattaforme diverse da Windows ---
 * Su Linux/macOS, posix_memalign usa free() normale. */
#ifndef compat_aligned_free
#define compat_aligned_free free
#endif

/* --- COMPAT_O_RDONLY: O_RDONLY con O_BINARY su Windows, O_RDONLY puro altrove --- */
#ifndef COMPAT_O_RDONLY
#define COMPAT_O_RDONLY O_RDONLY
#endif
#ifndef COMPAT_O_BINARY
#define COMPAT_O_BINARY 0
#endif

/* --- compat_open_overlapped altrove: una pread posizionale concorre gia',
 * non serve un secondo descrittore --- */
#ifndef compat_open_overlapped
#define compat_open_overlapped(path) (-1)
#endif

/* --- read-only file mapping -------------------------------------------------
 * A small ownership-carrying primitive for safetensors that are already in the
 * engine's final byte representation.  The caller gets a pointer to the exact
 * requested (possibly unaligned) range while this object retains the aligned
 * OS view needed to release it safely.
 *
 * This does not prefetch or lock pages.  Mapping changes ownership/accounting,
 * not the model's active working set: pages are faulted when the caller reads
 * them and remain reclaimable file-backed cache pages. */
typedef struct {
    void *base;
    size_t len;
#ifdef _WIN32
    HANDLE mapping;
#endif
} compat_ro_map;

static inline int compat_map_readonly(int fd, int64_t off, size_t len,
                                      compat_ro_map *map, const void **data)
{
    if (!map || !data || off < 0 || len == 0) { errno = EINVAL; return -1; }
    memset(map, 0, sizeof(*map));
#ifdef _WIN32
    intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1 || osfh == -2) { errno = EBADF; return -1; }
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint64_t gran = si.dwAllocationGranularity ? si.dwAllocationGranularity : 65536u;
    uint64_t aligned = (uint64_t)off - ((uint64_t)off % gran);
    uint64_t delta = (uint64_t)off - aligned;
    if (delta > SIZE_MAX || len > SIZE_MAX - (size_t)delta) { errno = EOVERFLOW; return -1; }
    size_t view_len = (size_t)delta + len;
    HANDLE fm = CreateFileMappingA((HANDLE)osfh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!fm) { errno = EIO; return -1; }
    void *base = MapViewOfFile(fm, FILE_MAP_READ,
                               (DWORD)(aligned >> 32), (DWORD)(aligned & 0xffffffffu),
                               view_len);
    if (!base) { CloseHandle(fm); errno = EIO; return -1; }
    map->base = base;
    map->len = view_len;
    map->mapping = fm;
    *data = (const char*)base + (size_t)delta;
#else
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) pg = 4096;
    uint64_t gran = (uint64_t)pg;
    uint64_t aligned = (uint64_t)off - ((uint64_t)off % gran);
    uint64_t delta = (uint64_t)off - aligned;
    if (delta > SIZE_MAX || len > SIZE_MAX - (size_t)delta) { errno = EOVERFLOW; return -1; }
    size_t view_len = (size_t)delta + len;
    void *base = mmap(NULL, view_len, PROT_READ, MAP_SHARED, fd, (off_t)aligned);
    if (base == MAP_FAILED) return -1;
    map->base = base;
    map->len = view_len;
    *data = (const char*)base + (size_t)delta;
#endif
    return 0;
}

static inline void compat_unmap_readonly(compat_ro_map *map)
{
    if (!map || !map->base) return;
#ifdef _WIN32
    UnmapViewOfFile(map->base);
    if (map->mapping) CloseHandle(map->mapping);
#else
    munmap(map->base, map->len);
#endif
    memset(map, 0, sizeof(*map));
}

/* --- coli_stdin_readable: "c'e' input su stdin adesso?", senza bloccare ---
 *
 * I serve loop di inkling.c e kimi_k3.c usavano select() su fd_set direttamente.
 * Su Windows quei simboli non esistono in quella forma e le due build FALLIVANO
 * (misurato: Linux ok, macOS ok, Windows/UCRT64 no) -- ed e' il motivo per cui
 * le release binarie hanno sempre contenuto il solo motore GLM.
 *
 * La logica Windows non e' una traduzione meccanica: ha assorbito due bug.
 *   #139  select() su un handle di pipe finisce in winsock e ritorna sempre
 *         SOCKET_ERROR, quindi il loop non accettava mai una richiesta.
 *   #195  le pipe anonime NON sono oggetti attendibili: WaitForSingleObject su
 *         di esse e' undefined, e PeekNamedPipe fallisce su handle di file o
 *         console. Su stdin non-pipe si riporta "niente da leggere" invece di
 *         bloccare il loop.
 * Duplicarla una terza volta avrebbe rifatto entrare quei due bug in due motori
 * dove nessuno li avrebbe cercati: sta qui una volta sola.
 *
 * static inline: e' un header condiviso, e un TU che non la usa non deve pagarla. */
#ifndef _WIN32
#include <sys/select.h>   /* select(), fd_set, struct timeval */
#endif

#ifdef _WIN32
static inline int coli_stdin_readable(void)
{
    HANDLE ih = (HANDLE)_get_osfhandle(_fileno(stdin));
    DWORD avail = 0;
    if (ih == INVALID_HANDLE_VALUE) return 0;
    if (PeekNamedPipe(ih, NULL, 0, NULL, &avail, NULL)) return avail > 0;
    /* A broken pipe (gateway closed stdin) fails PeekNamedPipe while POSIX select()
     * reports readable so the caller observes EOF instead of stalling until end-of-turn. */
    return GetLastError() == ERROR_BROKEN_PIPE ? 1 : 0;
}
#else
static inline int coli_stdin_readable(void)
{
    /* fd 0 letterale, non STDIN_FILENO: quella macro vive in <unistd.h>, che questo
     * header non include su tutte le piattaforme, e stdin e' 0 ovunque per POSIX. */
    fd_set r; struct timeval tv = {0, 0};
    FD_ZERO(&r); FD_SET(0, &r);
    return select(1, &r, NULL, NULL, &tv) > 0 && FD_ISSET(0, &r);
}
#endif

/* --- coli_serve_binary_mode: stdin/stdout in BINARY per il protocollo di serve ---
 *
 * I motori parlano un protocollo a BYTE con `coli`:
 *   stdout  \x01\x01READY\x01\x01\n, righe STAT, \x01\x01END\x01\x01\n
 *   stdin   righe di testo piu' i byte di controllo \x02RESET / \x02MORE
 * Il gateway confronta i sentinella con endswith() e una regex "^STAT ...", quindi
 * devono arrivare ESATTI (LF, senza CR).
 *
 * Su Windows il CRT apre entrambi gli handle in modalita' TEXT: stdout traduce
 * '\n' -> '\r\n' (il sentinella READY non combacia MAI e la chat si blocca senza
 * errore), e stdin traduce '\r\n' -> '\n' e rifiuta la scrittura di byte grezzi con
 * EINVAL, rompendo il protocollo di controllo. (#195)
 *
 * colibri.c lo fa da sempre; inkling.c e kimi_k3.c sono nati senza, e nessuno se n'e'
 * accorto finche' le release binarie non hanno iniziato a contenere quei motori
 * (#720 -> #748: Kimi K3 su Windows caricava 93 layer in 42 minuti e poi restava
 * fermo per sempre, perche' il gateway aspettava un byte gia' storpiato).
 * Sta QUI e non copiato in ogni motore: e' esattamente cosi' che era sparito.
 *
 * No-op su Linux/macOS. */
static inline void coli_serve_binary_mode(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdin),  _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    setvbuf(stdout, NULL, _IONBF, 0);
#endif
}

/* A release archive ships the ENGINES next to the launcher, so on Windows the
 * first thing a new user does is double-click `colibri.exe` from Explorer. The
 * engine has no model to load, prints one line and exits -- the console window
 * appears and vanishes, which reads as "the program does not start" (#1241).
 *
 * GetConsoleProcessList reports how many processes share this console: a run
 * started from a shell has at least the shell too, while a double-click leaves
 * the engine alone on a console Windows destroys the moment it exits. That is
 * the only case where holding the window is right, and it is exactly the case
 * where the message would otherwise be unreadable.
 *
 * No-op on Linux/macOS, and no-op on Windows whenever a shell, a script, the
 * `coli` launcher or CI is on the other end.
 *
 * This is the belt, not the braces: an engine that re-execs itself for OpenMP
 * tuning can still be sharing the console with the exiting parent at the moment
 * we look, and then the message prints without the pause. `coli.cmd` -- shipped
 * in the Windows archive and always correct -- is the supported entry point. */
static inline int coli_console_is_own(void)
{
#ifdef _WIN32
    DWORD owners[2];
    return GetConsoleProcessList(owners, 2) == 1;
#else
    return 0;
#endif
}

static inline void coli_hold_console(void)
{
    if (!coli_console_is_own()) return;
    fprintf(stderr, "\nPress Enter to close this window. ");
    fflush(stderr);
    int c;
    while ((c = getchar()) != '\n' && c != EOF) { }
}

/* One wording for every engine: what this binary is, and the command that does
 * what the user was trying to do. Called on the "no model" exit path, which is
 * where a bare launch lands. `engine` is the family name for the message,
 * `by_hand` how this binary itself is run (they differ: some read the model
 * from SNAP, some from their first argument; #1906). */
static inline void coli_print_launcher_help(const char *engine, const char *by_hand)
{
#ifdef _WIN32
    const char *run = "coli.cmd";
#else
    const char *run = "./coli";
#endif
    fprintf(stderr,
        "colibri: this is the %s engine, and it was started without a model.\n"
        "The engine is not the program you run directly -- the launcher is:\n"
        "\n"
        "    %s chat  --model <model directory>    interactive chat\n"
        "    %s serve --model <model directory>    OpenAI-compatible API\n"
        "    %s web   --model <model directory>    API plus the dashboard\n"
        "    %s doctor --model <model directory>   check a model is usable\n"
        "\n"
        "The launcher needs Python 3 and picks the right engine for the model.\n"
        "(Running the engine by hand: %s)\n"
        "Getting a model, step by step: https://github.com/JustVugg/colibri"
        "/blob/main/docs/quickstart.md\n",
        engine, run, run, run, run, by_hand);
    coli_hold_console();
}

/* --- RAM disponibile ADESSO, in GB, per tutte le piattaforme ---------------
 * "Disponibile" = recuperabile senza swap: MemAvailable su Linux; free +
 * file-backed + purgeable su macOS; su Windows ullAvailPhys MA limitata da
 * ullAvailPageFile, il commit ancora concedibile: e' quello che decide se
 * il prossimo malloc riesce, e su una macchina con pagefile piccolo puo'
 * essere molto meno della RAM fisica libera.
 *
 * #1375: glm53.c leggeva /proc/meminfo ovunque, e su Windows quel file non
 * esiste: la funzione tornava 0, il budget della cache esperti si clampava a
 * 1 GB, e Flash su Windows girava con uno slot per layer. colibri.c aveva la
 * versione giusta (macOS + Windows) da mesi, come funzione sua. Due copie di
 * cui una sbagliata: ora e' una, qui, e i motori la chiamano.
 * 0 = non misurabile; e' il chiamante a decidere il fallback. */
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif
#include <unistd.h>
#include <stdio.h>

/* --- the cgroup's room: in a container its limit is the RAM there is -------
 * /proc/meminfo shows the whole machine, and a container started with a
 * memory limit is killed at that limit however much the machine has free (a
 * Vast.ai container with an RTX PRO 4000: MemAvailable 195.7 GiB, memory.max
 * 120.7 GiB). This is resource_plan.py memory_available's walk without
 * mountinfo, smaller: every cgroup from the process's own (/proc/self/cgroup)
 * up to the mount's root, in v2 (memory.max, memory.current) or, where v2
 * shows none, in v1 (memory.limit_in_bytes, memory.usage_in_bytes, under
 * <root>/memory). A cgroup's room is its limit minus its usage, plus its file
 * cache (memory.stat's inactive and active file pages): the kernel takes the
 * cache back before it kills, and MemAvailable counts it as free too. The
 * planner adds only the inactive pages; here an engine that has read its model
 * would see its own cache as spent. A file that does not parse adds nothing.
 * Returns 1, with the tightest finite limit and room in bytes, when the walk
 * finds a limit, else 0. The paths are parameters for
 * tests/test_compat_cgroup.c. compat_meminfo_gb takes the smaller of the
 * machine's and the cgroup's, for the total and the available. */
static inline int compat_cg_read(const char *path, char *buf, size_t n){
    FILE *f = fopen(path, "r");
    if(!f) return -1;
    size_t k = fread(buf, 1, n - 1, f);
    fclose(f);
    buf[k] = 0;
    return (int)k;
}
/* a counter as the kernel writes it: digits, then a newline or the end */
static inline int compat_cg_u64(const char *s, uint64_t *v){
    uint64_t x = 0; int d = 0;
    for(; *s >= '0' && *s <= '9'; s++, d++){
        if(x > (UINT64_MAX - (uint64_t)(*s - '0')) / 10) return 0;
        x = x * 10 + (uint64_t)(*s - '0');
    }
    if(!d || (*s && *s != '\n')) return 0;
    *v = x;
    return 1;
}
/* parses an unsigned 64-bit integer, advancing *sp past digits and leading/trailing spaces */
static inline int compat_cg_u64_field(const char **sp, uint64_t *v){
    const char *s = *sp;
    while(*s == ' ' || *s == '\t') s++;
    uint64_t x = 0; int d = 0;
    for(; *s >= '0' && *s <= '9'; s++, d++){
        if(x > (UINT64_MAX - (uint64_t)(*s - '0')) / 10) return 0;
        x = x * 10 + (uint64_t)(*s - '0');
    }
    if(!d) return 0;
    while(*s == ' ' || *s == '\t') s++;
    *v = x;
    *sp = s;
    return 1;
}
/* 1 when dir has both controls; *lim and *room (UINT64_MAX: none yet) keep the
 * tighter of theirs and this cgroup's, and an unlimited one changes neither */
static inline int compat_cg_pair(const char *dir, int v1, uint64_t *lim, uint64_t *room){
    char p[1400], a[64], b[64];
    snprintf(p, sizeof p, "%s/%s", dir, v1 ? "memory.limit_in_bytes" : "memory.max");
    int la = compat_cg_read(p, a, sizeof a);
    snprintf(p, sizeof p, "%s/%s", dir, v1 ? "memory.usage_in_bytes" : "memory.current");
    int lb = compat_cg_read(p, b, sizeof b);
    uint64_t l, cur;
    if(la < 0 || lb < 0 || !compat_cg_u64(b, &cur)) return la >= 0 && lb >= 0;
    if(!compat_cg_u64(a, &l) || (v1 && l >= (1ull << 60))) return 1;   /* v2 "max"; v1's unlimited sits near 2^63 */
    uint64_t ina = 0, act = 0;   /* the file cache, inactive and active */
    snprintf(p, sizeof p, "%s/memory.stat", dir);
    FILE *f = fopen(p, "r");
    if(f){
        const char *ki = v1 ? "total_inactive_file " : "inactive_file ";
        const char *ka = v1 ? "total_active_file " : "active_file ";
        size_t ni = strlen(ki), na = strlen(ka);
        char ln[256]; int gi = 0, ga = 0;
        while((!gi || !ga) && fgets(ln, sizeof ln, f)){
            if(!gi && !strncmp(ln, ki, ni)) gi = compat_cg_u64(ln + ni, &ina);
            if(!ga && !strncmp(ln, ka, na)) ga = compat_cg_u64(ln + na, &act);
        }
        fclose(f);
    }
    uint64_t ws = cur > ina ? cur - ina : 0;   /* what the kernel cannot take back */
    ws = ws > act ? ws - act : 0;
    uint64_t r = l > ws ? l - ws : 0;
    if(l < *lim) *lim = l;
    if(r < *room) *room = r;
    return 1;
}
/* a ".." in the path: a cgroup outside this one's namespace (a Colab VM:
 * 0::/../../jupyter-children), whose ancestors the mount does not show; the
 * planner refuses it, and here nothing is read */
static inline int compat_cg_outside(const char *p){
    for(const char *s = p; (s = strstr(s, "/..")) != NULL; s += 3)
        if(s[3] == '/' || s[3] == 0) return 1;
    return 0;
}
/* the walk from the leaf up to root: a leaf the mount does not show (a runtime
 * that mounts the process's own cgroup at the root) adds nothing */
static inline int compat_cg_walk(const char *root, const char *member, int v1, uint64_t *lim, uint64_t *room){
    char dir[1300]; int seen = 0;
    if(snprintf(dir, sizeof dir, "%s%s", root, member) >= (int)sizeof dir) return 0;
    size_t base = strlen(root);
    for(int i = 0; i < 64; i++){
        seen |= compat_cg_pair(dir, v1, lim, room);
        char *s = strrchr(dir + base, '/');
        if(!s) break;
        *s = 0;
    }
    return seen;
}
static inline int compat_cgroup_room(const char *root, const char *proc_cgroup, uint64_t *limit, uint64_t *room){
    char buf[8192], v2[1024] = "", v1[1024] = "";
    int has2 = 0, has1 = 0;
    uint64_t lim = UINT64_MAX, rm = UINT64_MAX;
    *limit = *room = 0;
    if(compat_cg_read(proc_cgroup, buf, sizeof buf) <= 0) return 0;
    /* hierarchy:controllers:path, a line each; v2's is 0 with no controllers */
    for(char *ln = buf; ln && *ln; ){
        char *nl = strchr(ln, '\n'); if(nl) *nl = 0;
        char *c1 = strchr(ln, ':'), *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if(c2 && c2[1] == '/' && strlen(c2 + 1) < sizeof v2){
            *c1 = *c2 = 0;
            if(!strcmp(ln, "0") && !c1[1]){ strcpy(v2, c2 + 1); has2 = 1; }
            for(const char *t = c1 + 1; *t; ){
                size_t k = strcspn(t, ",");
                if(k == 6 && !strncmp(t, "memory", 6)){ strcpy(v1, c2 + 1); has1 = 1; }
                t += k + (t[k] == ',');
            }
        }
        ln = nl ? nl + 1 : NULL;
    }
    if((has2 && compat_cg_outside(v2)) || (has1 && compat_cg_outside(v1))) return 0;
    if(!strcmp(v2, "/")) v2[0] = 0;   /* the root: the walk is the mount's root alone */
    if(!strcmp(v1, "/")) v1[0] = 0;
    char r1[256];
    if(!(has2 && compat_cg_walk(root, v2, 0, &lim, &rm)) && has1 &&
       snprintf(r1, sizeof r1, "%s/memory", root) < (int)sizeof r1)
        compat_cg_walk(r1, v1, 1, &lim, &rm);
    if(lim == UINT64_MAX) return 0;
    *limit = lim; *room = rm;
    return 1;
}

/* --- the cgroup's CPU quota: bounds OpenMP team sizing in a container (#2914) ---
 * In cgroup v2, cpu.max holds "<quota> <period>" or "max <period>".
 * In cgroup v1, cpu.cfs_quota_us and cpu.cfs_period_us hold quota and period.
 * When a quota is set, effective allowed cores = quota / period.
 * Ancestor cgroups are walked from the member directory up to root, keeping the
 * tightest (smallest) finite quota in cores. */
static inline int compat_cg_cpu_pair(const char *dir, int v1, double *quota){
    if(!v1){
        /* v2: cpu.max contains "<quota> <period>" or "max <period>" */
        char p[1400], buf[128];
        snprintf(p, sizeof p, "%s/cpu.max", dir);
        if(compat_cg_read(p, buf, sizeof buf) <= 0) return 0;
        const char *s = buf;
        while(*s == ' ' || *s == '\t') s++;
        if(!strncmp(s, "max", 3)) return 1; /* explicitly unlimited */
        uint64_t q = 0, per = 0;
        if(!compat_cg_u64_field(&s, &q)) return 0;
        if(!compat_cg_u64_field(&s, &per) || per == 0) return 0;
        double cores = (double)q / (double)per;
        if(cores > 0.0 && (*quota <= 0.0 || cores < *quota)) *quota = cores;
        return 1;
    } else {
        /* v1: cpu.cfs_quota_us and cpu.cfs_period_us */
        char p[1400], buf[64];
        snprintf(p, sizeof p, "%s/cpu.cfs_quota_us", dir);
        if(compat_cg_read(p, buf, sizeof buf) <= 0) return 0;
        const char *s = buf;
        while(*s == ' ' || *s == '\t') s++;
        if(*s == '-' || !strncmp(s, "-1", 2)) return 1; /* -1: unlimited */
        uint64_t q = 0, per = 0;
        if(!compat_cg_u64(s, &q) || q == 0) return 0;
        snprintf(p, sizeof p, "%s/cpu.cfs_period_us", dir);
        if(compat_cg_read(p, buf, sizeof buf) <= 0) return 0;
        s = buf;
        while(*s == ' ' || *s == '\t') s++;
        if(!compat_cg_u64(s, &per) || per == 0) return 0;
        double cores = (double)q / (double)per;
        if(cores > 0.0 && (*quota <= 0.0 || cores < *quota)) *quota = cores;
        return 1;
    }
}

static inline int compat_cg_cpu_walk(const char *root, const char *member, int v1, double *quota){
    char dir[1300]; int seen = 0;
    if(snprintf(dir, sizeof dir, "%s%s", root, member) >= (int)sizeof dir) return 0;
    size_t base = strlen(root);
    for(int i = 0; i < 64; i++){
        seen |= compat_cg_cpu_pair(dir, v1, quota);
        char *s = strrchr(dir + base, '/');
        if(!s) break;
        *s = 0;
    }
    return seen;
}

static inline int compat_cgroup_cpu_quota(const char *root, const char *proc_cgroup, double *quota){
    char buf[8192], v2[1024] = "", v1[1024] = "";
    int has2 = 0, has1 = 0;
    double q = 0.0;
    if(quota) *quota = 0.0;
    if(compat_cg_read(proc_cgroup, buf, sizeof buf) <= 0) return 0;
    for(char *ln = buf; ln && *ln; ){
        char *nl = strchr(ln, '\n'); if(nl) *nl = 0;
        char *c1 = strchr(ln, ':'), *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if(c2 && c2[1] == '/' && strlen(c2 + 1) < sizeof v2){
            *c1 = *c2 = 0;
            if(!strcmp(ln, "0") && !c1[1]){ strcpy(v2, c2 + 1); has2 = 1; }
            for(const char *t = c1 + 1; *t; ){
                size_t k = strcspn(t, ",");
                if(k == 3 && !strncmp(t, "cpu", 3)){ strcpy(v1, c2 + 1); has1 = 1; }
                t += k + (t[k] == ',');
            }
        }
        ln = nl ? nl + 1 : NULL;
    }
    if((has2 && compat_cg_outside(v2)) || (has1 && compat_cg_outside(v1))) return 0;
    if(!strcmp(v2, "/")) v2[0] = 0;
    if(!strcmp(v1, "/")) v1[0] = 0;
    char r1[256];
    int ok = 0;
    if(has2) ok = compat_cg_cpu_walk(root, v2, 0, &q);
    if(!ok && has1){
        if(snprintf(r1, sizeof r1, "%s/cpu", root) < (int)sizeof r1)
            ok = compat_cg_cpu_walk(r1, v1, 1, &q);
        if(!ok && snprintf(r1, sizeof r1, "%s/cpu,cpuacct", root) < (int)sizeof r1)
            ok = compat_cg_cpu_walk(r1, v1, 1, &q);
        if(!ok)
            ok = compat_cg_cpu_walk(root, v1, 1, &q);
    }
    if(q <= 0.0) return 0;
    if(quota) *quota = q;
    return 1;
}

/* Returns the maximum safe OpenMP thread count under container cgroup CPU quota,
 * or 0 if unconstrained / not measurable. Uses the floor of fractional quota
 * (e.g. 7.65 -> 7) to avoid CFS quota throttling (#2914). COLIBRI_CGROUP_ROOT and
 * COLIBRI_PROC_CGROUP point it at a fixture tree (tests/test_omp_tune.c); nothing
 * else sets them. */
static inline int compat_cgroup_cpu_limit(double *quota_out){
    const char *root = getenv("COLIBRI_CGROUP_ROOT");
    const char *proc = getenv("COLIBRI_PROC_CGROUP");
#ifdef __linux__
    if(!root) root = "/sys/fs/cgroup";
    if(!proc) proc = "/proc/self/cgroup";
#endif
    if(root && proc){
        double q = 0.0;
        if(compat_cgroup_cpu_quota(root, proc, &q) && q > 0.0){
            if(quota_out) *quota_out = q;
            int t = (int)q;
            return t >= 1 ? t : 1;
        }
    }
    if(quota_out) *quota_out = 0.0;
    return 0;
}

/* the machine's numbers (GB, 0 = not measured) bounded by a cgroup's limit and room (bytes) */
static inline void compat_cg_bound(double *total, double *avail, uint64_t lim, uint64_t room){
    double l = lim / 1e9, r = room / 1e9;
    if(r < 1e-9) r = 1e-9;   /* nothing left is still a measure: 0 would read as "not measurable" */
    if(*total == 0 || l < *total) *total = l;
    if(*avail == 0 || r < *avail) *avail = r;
}

/* Total AND available in one call, one pass.
 *
 * "Available" alone was consolidated here by #1375 because there were two
 * copies of it and one was wrong. "Total" is now in the same position: every
 * caller that wants it hand-rolls its own #ifdef ladder (olmoe.c uses
 * sysconf(_SC_PHYS_PAGES), glm53.c read /proc/meminfo unconditionally),
 * and those definitions do not agree.
 * A budget computed from a total and an available that came from two
 * different definitions is not a budget, it is a coincidence.
 *
 * One pass also matters on Linux specifically: MemTotal and MemAvailable are
 * two lines of the same file, and reading it twice to get them is both a
 * second open and a second chance to read a file that changed underneath.
 *
 * On Linux a cgroup's limit and room bound both numbers (compat_cgroup_room),
 * which takes a few more small reads.
 *
 * 0 means "not measurable" for either field; the caller decides the fallback. */
#ifdef __FreeBSD__
/* One numeric sysctl, by name. FreeBSD's page counters are 32-bit (vm.stats.vm.*)
 * and hw.physmem is a 64-bit unsigned long: take either size, so a counter the
 * kernel widens later still reads. 1 on success. */
static inline int compat_sysctl_u64(const char *name, uint64_t *v){
    unsigned char buf[8] = {0};
    size_t len = sizeof buf;
    if(sysctlbyname(name, buf, &len, NULL, 0) != 0) return 0;
    if(len == 4){ uint32_t x; memcpy(&x, buf, 4); *v = x; return 1; }
    if(len == 8){ uint64_t x; memcpy(&x, buf, 8); *v = x; return 1; }
    return 0;
}
#endif

static inline void compat_meminfo_gb(double *total_gb, double *avail_gb){
    double total = 0, avail = 0;
#ifdef __APPLE__
    uint64_t memsize = 0; size_t len = sizeof memsize;
    if(sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) == 0) total = (double)memsize / 1e9;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t vm;
    /* What macOS can take back without compressing or swapping: free pages,
     * file-backed pages (clean ones can be dropped from either queue) and
     * purgeable pages; physical memory less Activity Monitor's "Memory Used".
     * Not inactive_count: that queue also holds anonymous pages, which can only
     * be compressed or swapped, and it leaves out file pages still active
     * (#1614, #2785). It can, not it will: the compressor is not modeled.
     * The terms are vm_stat's: "Pages free" is free_count - speculative_count,
     * "File-backed pages" external_page_count. Speculative (read-ahead) pages
     * come out of free_count; whether external_page_count holds them depends on
     * the macOS version (on 15.6 it does not), so they count once or not at all,
     * never twice. The counts are in kernel pages, so vm_kernel_page_size (vm_stat's),
     * not the process's (4 KiB under Rosetta on a 16 KiB kernel).
     * resource_plan.darwin_available_bytes reads the same three vm_stat lines. */
    if(host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS)
        avail = ((double)vm.free_count - (double)vm.speculative_count
                 + (double)vm.external_page_count + (double)vm.purgeable_count)
                * (double)vm_kernel_page_size / 1e9;
#elif defined(_WIN32)
    MEMORYSTATUSEX msx = {0};
    msx.dwLength = sizeof(msx);
    if(GlobalMemoryStatusEx(&msx)){
        total = (double)msx.ullTotalPhys / 1e9;
        double phys = (double)msx.ullAvailPhys / 1e9;
        /* the page files' growth too (compat_commit_growth, above) */
        double commit = (double)(msx.ullAvailPageFile + compat_commit_growth(msx.ullTotalPhys)) / 1e9;
        avail = commit > 0 && commit < phys ? commit : phys;
    }
#elif defined(__FreeBSD__)
    /* FreeBSD has no /proc/meminfo (linprocfs is optional and rarely mounted), so
     * this branch used to fall through to the Linux one and measure 0. The total is
     * hw.physmem. Available, the counterpart of Linux's MemAvailable and of the
     * macOS branch above, is free + inactive pages: inactive pages hold clean or
     * cached data the kernel can reuse without writing anything. Left out, as
     * MemAvailable leaves them out: the laundry queue (dirty pages that must be
     * written back first) and ZFS's ARC (wired). */
    uint64_t physmem = 0, free_pages = 0, inactive_pages = 0, page_size = 0;
    if(compat_sysctl_u64("hw.physmem", &physmem)) total = (double)physmem / 1e9;
    if(compat_sysctl_u64("vm.stats.vm.v_free_count", &free_pages)
       && compat_sysctl_u64("vm.stats.vm.v_inactive_count", &inactive_pages)
       && compat_sysctl_u64("vm.stats.vm.v_page_size", &page_size))
        avail = ((double)free_pages + (double)inactive_pages) * (double)page_size / 1e9;
#else
    FILE *f = fopen("/proc/meminfo", "r");
    if(f){
        char ln[256]; double kb;
        /* /proc/meminfo's "kB" is KiB (1024 B), so a GB is kb*1024/1e9, not
         * kb/1e6. The old kb/1e6 understated by 2.3% -- harmless while the
         * number was only ever compared against itself, but glm53 now weighs
         * it against a model size computed from byte counts (/1e9, true GB),
         * and a budget that subtracts true GB from understated GB is wrong in
         * the direction that matters: it hands back less than it should. */
        /* MemTotal precedes MemAvailable in /proc/meminfo, but do not rely on
         * the order: stop only once both have been seen. */
        while((total == 0 || avail == 0) && fgets(ln, sizeof ln, f)){
            if(total == 0 && sscanf(ln, "MemTotal: %lf", &kb) == 1){ total = kb * 1024.0 / 1e9; continue; }
            if(avail == 0 && sscanf(ln, "MemAvailable: %lf", &kb) == 1) avail = kb * 1024.0 / 1e9;
        }
        fclose(f);
    }
    uint64_t lim, room;   /* a container's limit (compat_cgroup_room) */
    if(compat_cgroup_room("/sys/fs/cgroup", "/proc/self/cgroup", &lim, &room))
        compat_cg_bound(&total, &avail, lim, room);
#endif
    if(total_gb) *total_gb = total;
    if(avail_gb) *avail_gb = avail;
}

static inline double compat_mem_available_gb(void){
    double avail = 0;
    compat_meminfo_gb(NULL, &avail);
    return avail;
}

/* --- the monotonic clock and the peak resident set, one definition for the engines ---
 * Each engine had its own copy, and the copies of rss_gb had come to disagree: GiB in most,
 * GB in DeepSeek V4.1 and MiMo, and GLM-5.3 divided macOS's bytes as if they were KB (a
 * resident set a thousand times too large). ru_maxrss is in bytes on macOS and in KB on
 * Linux and in the Windows shim above; the answer is GiB, as `resident` is everywhere else. */
#include <time.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif
static inline double compat_now_s(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static inline double compat_rss_gb(void){
    struct rusage r; getrusage(RUSAGE_SELF, &r);
#ifdef __APPLE__
    return r.ru_maxrss / (1024.0 * 1024.0 * 1024.0);
#else
    return r.ru_maxrss / (1024.0 * 1024.0);
#endif
}

/* Overflow-checked float buffer allocator shared by the engines (PR #25):
 * rejects negative counts and byte-count wrap on hostile model headers. */
static inline float *coli_falloc(int64_t n){
    if(n < 0 || (uint64_t)n > SIZE_MAX / sizeof(float)){
        fprintf(stderr, "falloc: n=%lld is out of range\n", (long long)n);
        exit(1);
    }
    float *p = (float *)malloc((size_t)n * sizeof(float));
    if(!p && n){
        fprintf(stderr, "OOM allocating %lld floats\n", (long long)n);
        exit(1);
    }
    return p;
}

/* COLI_LOGIT_DUMP=1: print each step's top-5 id:logit to stderr for backend
 * exactness and prefix-reuse triage. Shared across all engines. */
static inline void coli_logit_dump(const float *lo, int V){
    static int dump = -1;
    if(dump < 0) dump = getenv("COLI_LOGIT_DUMP") ? 1 : 0;
    if(!dump) return;
    int id[5] = {-1, -1, -1, -1, -1};
    float v[5] = {-3e38f, -3e38f, -3e38f, -3e38f, -3e38f};
    for(int t = 0; t < V; t++){
        const float x = lo[t];
        for(int k = 0; k < 5; k++) if(x > v[k]){
            for(int j = 4; j > k; j--){ v[j] = v[j - 1]; id[j] = id[j - 1]; }
            v[k] = x; id[k] = t; break;
        }
    }
    fprintf(stderr, "[LOGITS]");
    for(int k = 0; k < 5; k++) fprintf(stderr, " %d:%.6f", id[k], v[k]);
    fprintf(stderr, "\n");
}

/* Per-request deterministic RNG (splitmix64 -> xorshift64*, #1698).
 * Any 64-bit seed (including 0) maps to a non-zero state; returns uniform [0, 1). */
static inline uint64_t coli_rng_seed(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return z ? z : 0x9E3779B97F4A7C15ULL;
}
static inline double coli_rng_u01(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *state = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}


#endif /* COMPAT_H */
