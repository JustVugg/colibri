"""A GGUF may only declare ggml's own tensor types, never the engine's interleaved forms.

GQ_*_R16 (ggml_quants.h, ids GQ_Q2_0_R16 .. GQ_R16_END - 1) are layouts the engine builds at load, and only for whole
groups of 16 rows. A file that declares one is read as if it already were interleaved: a matrix
whose rows are not a multiple of 16 is then read past its bytes (gq_r16_dequant_row reads a
whole group). gguf.h must refuse those ids like any other type it cannot hold.

GQ_F8_E4M3 (44) is the engine's own id for the GGUF table's plain type 43 (plain F8_E4M3, a byte a
value), told apart from colibri's 43 (MXFP8, 33 bytes per 32) by the room the tensor has up to the
next tensor or the end of the file. A file may not declare 44: the table's next type will be 44.
"""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

FILE_TYPES = {"F32": 0, "Q4_0": 2, "Q8_0": 8, "Q4_K": 12, "IQ4_XS": 23, "Q2_0": 42, "MXFP8": 43}


class GgufInternalTypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory()
        cls.exe = Path(cls.build.name) / 'reader'
        src = Path(cls.build.name) / 'reader.c'
        src.write_text('#include "gguf.h"\nint main(int argc,char **argv){'
                       'if(argc==1){printf("%d %d %d\\n",GQ_TYPE_MAX,GQ_Q2_0_R16,GQ_R16_END);return 0;}'
                       'gguf_ctx g;if(argc<2||argc>3)return 2;gguf_header_only=argc==2;'
                       'if(gguf_open(&g,argv[1])){fprintf(stderr,"%s\\n",g.err);return 1;}'
                       'for(int i=0;i<g.n_tensors;i++)printf("%d %lld\\n",g.t[i].type,(long long)g.t[i].nbytes);'
                       'gguf_close(&g);return 0;}\n')
        subprocess.run([os.environ.get('CC', 'cc'), '-std=c11', '-D_GNU_SOURCE',
                        '-Wall', '-Wextra', '-Wno-unused-function', '-I', str(ROOT),
                        str(src), '-lm', '-o', str(cls.exe)], check=True)
        # the end of ggml's table and the interleaved ids as ggml_quants.h numbers them today
        # (a type or a form added later is covered too)
        top, lo, end = map(int, subprocess.run([str(cls.exe)], capture_output=True, text=True,
                                               check=True).stdout.split())
        cls.top, cls.r16_ids, cls.past = top, range(lo, end), end

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def _open(self, dtype, dims=(256, 1)):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.gguf'
            tensor = (struct.pack('<Q', 1) + b'w' + struct.pack('<I', len(dims))
                      + struct.pack('<%dQ' % len(dims), *dims) + struct.pack('<IQ', dtype, 0))
            path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 1, 0) + tensor)
            return subprocess.run([str(self.exe), str(path)], capture_output=True)

    def test_interleaved_ids_are_refused(self):
        for dtype in self.r16_ids:
            for dims in ((256, 1), (256, 16)):
                with self.subTest(dtype=dtype, dims=dims):
                    result = self._open(dtype, dims)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(b'cannot hold rows', result.stderr)

    def test_ids_past_the_table_are_refused(self):
        for dtype in (self.top, 63, self.past, 0xFFFFFFFF):
            with self.subTest(dtype=dtype):
                result = self._open(dtype)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(b'cannot hold rows', result.stderr)

    def test_engine_f8_e4m3_id_is_refused(self):
        result = self._open(44)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b'cannot hold rows', result.stderr)

    def _layout(self, tensors, data_len, full):
        """tensors: (name, ne0, rows, type, offset), then data_len bytes of data. [(type, nbytes)]"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.gguf'
            hdr = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), 0)
            for name, ne0, rows, dtype, off in tensors:
                hdr += struct.pack('<Q', len(name)) + name + struct.pack('<IQQIQ', 2, ne0, rows, dtype, off)
            hdr += bytes(-len(hdr) % 32)
            path.write_bytes(hdr + bytes(data_len))
            r = subprocess.run([str(self.exe), str(path)] + (['full'] if full else []),
                               capture_output=True, text=True)
            if r.returncode:
                return r.stderr
            return [tuple(map(int, ln.split())) for ln in r.stdout.splitlines()]

    def test_type_43_at_a_byte_a_value_is_f8_e4m3(self):
        n, mx = 96 * 64, 96 * 64 * 33 // 32
        # the last tensor of a file (AngelSlim's Engram part): told by the end of the file
        self.assertEqual(self._layout([(b'e', 96, 64, 43, 0)], n, True), [(44, n)])
        self.assertEqual(self._layout([(b'e', 96, 64, 43, 0)], mx, True), [(43, mx)])
        # a tensor before another: told by the next offset, from the header alone too
        for full in (True, False):
            with self.subTest(full=full):
                self.assertEqual(self._layout([(b'e', 96, 64, 43, 0), (b'w', 32, 1, 0, n)], n + 128, full),
                                 [(44, n), (0, 128)])
                self.assertEqual(self._layout([(b'e', 96, 64, 43, 0), (b'w', 32, 1, 0, mx)], mx + 128, full),
                                 [(43, mx), (0, 128)])

    def test_type_43_cut_short_is_refused(self):
        # an MXFP8 file cut short is not reread as E4M3 unless it ends within one alignment of a
        # byte a value; anywhere else it stays a tensor that lies outside the file
        self.assertIn('outside the file', self._layout([(b'e', 96, 64, 43, 0)], 96 * 64 + 100, True))

    def test_file_types_still_open(self):
        for name, dtype in FILE_TYPES.items():
            with self.subTest(type=name):
                result = self._open(dtype)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
