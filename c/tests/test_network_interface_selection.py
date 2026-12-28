#!/usr/bin/env python3
"""Unit tests for cross-platform network interface detection and interactive
selection in c/setup_hw.py and c/setup_flow.py."""
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.realpath(__file__))
C_DIR = os.path.dirname(HERE)
if C_DIR not in sys.path:
    sys.path.insert(0, C_DIR)

import openai_server  # noqa: E402
import setup_flow  # noqa: E402
import setup_hw  # noqa: E402


class FakeUI:
    def __init__(self, answers=(), interactive=True):
        self.interactive = interactive
        self.answers = list(answers)
        self.messages = []

    def say(self, text=""):
        self.messages.append(text)

    def ask(self, question, default=""):
        if not self.interactive:
            return default
        if self.answers:
            return self.answers.pop(0)
        return default

    def confirm(self, question, default=True):
        if not self.interactive:
            return default
        answer = self.ask(question, "")
        if not answer:
            return default
        return answer.lower().startswith("y")


class TestInterfaceParsers(unittest.TestCase):
    def test_ip_json(self):
        sample = json.dumps([
            {
                "ifname": "lo",
                "flags": ["LOOPBACK", "UP", "LOWER_UP"],
                "operstate": "UNKNOWN",
                "addr_info": [{"family": "inet", "local": "127.0.0.1"}],
            },
            {
                "ifname": "eth0",
                "flags": ["BROADCAST", "MULTICAST", "UP", "LOWER_UP"],
                "operstate": "UP",
                "addr_info": [{"family": "inet", "local": "192.168.1.42"}],
            },
            {
                "ifname": "eth1",
                "flags": ["BROADCAST", "MULTICAST"],
                "operstate": "DOWN",
                "addr_info": [{"family": "inet", "local": "10.0.0.99"}],
            },
            {
                "ifname": "wlan0",
                "flags": ["BROADCAST", "MULTICAST", "UP"],
                "operstate": "UP",
                "addr_info": [
                    {"family": "inet6", "local": "fe80::1"},
                    {"family": "inet", "local": "10.0.0.5"},
                ],
            },
        ])
        items = setup_hw.interfaces_from_ip_json(sample)
        self.assertEqual(
            items,
            [
                {"name": "eth0", "ip": "192.168.1.42"},
                {"name": "wlan0", "ip": "10.0.0.5"},
            ],
        )

    def test_ip_json_invalid(self):
        self.assertEqual(setup_hw.interfaces_from_ip_json("not json"), [])

    def test_ip_text(self):
        sample = """\
1: lo: <LOOPBACK,UP,LOWER_UP> mtu 65536 qdisc noqueue state UNKNOWN group default qlen 1000
    inet 127.0.0.1/8 scope host lo
2: enp3s0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 qdisc fq_codel state UP group default qlen 1000
    inet 192.168.1.10/24 brd 192.168.1.255 scope global dynamic noprefixroute enp3s0
3: docker0: <NO-CARRIER,BROADCAST,MULTICAST,UP> mtu 1500 qdisc noqueue state DOWN
    inet 172.17.0.1/16 brd 172.17.255.255 scope global docker0
4: wlp4s0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 qdisc noqueue state UP
    inet 10.20.30.40/24 scope global wlp4s0
"""
        items = setup_hw.interfaces_from_ip_text(sample)
        self.assertEqual(
            items,
            [
                {"name": "enp3s0", "ip": "192.168.1.10"},
                {"name": "wlp4s0", "ip": "10.20.30.40"},
            ],
        )

    def test_ifconfig(self):
        sample = """\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 192.168.0.15 netmask 0xffffff00 broadcast 192.168.0.255
"""
        items = setup_hw.interfaces_from_ifconfig(sample)
        self.assertEqual(items, [{"name": "en0", "ip": "192.168.0.15"}])

    def test_ipconfig_windows(self):
        sample = """\
Windows IP Configuration

Ethernet adapter Ethernet:

   Media State . . . . . . . . . . . : Media disconnected

Wireless LAN adapter Wi-Fi:

   Connection-specific DNS Suffix  . : home
   IPv4 Address. . . . . . . . . . . : 192.168.1.55
   Subnet Mask . . . . . . . . . . . : 255.255.255.0

Ethernet adapter vEthernet (WSL):

   IPv4 Address. . . . . . . . . . . : 172.24.16.1
   Subnet Mask . . . . . . . . . . . : 255.255.240.0
"""
        items = setup_hw.interfaces_from_ipconfig(sample)
        self.assertEqual(
            items,
            [
                {"name": "Wi-Fi", "ip": "192.168.1.55"},
                {"name": "vEthernet (WSL)", "ip": "172.24.16.1"},
            ],
        )

    def test_normalize_interfaces(self):
        raw = [
            {"name": "apipa", "ip": "169.254.1.2"},
            {"name": "any", "ip": "0.0.0.0"},
            {"name": "lo2", "ip": "127.0.1.1"},
            {"name": "eth0", "ip": "192.168.1.42"},
            {"name": "eth0-dup", "ip": "192.168.1.42"},
            {"name": "wlan0", "ip": "10.0.0.5"},
        ]
        norm = setup_hw._normalize_interfaces(raw)
        self.assertEqual(
            norm,
            [
                {"name": "loopback", "ip": "127.0.0.1", "loopback": True},
                {"name": "eth0", "ip": "192.168.1.42", "loopback": False},
                {"name": "wlan0", "ip": "10.0.0.5", "loopback": False},
            ],
        )


class TestChooseHost(unittest.TestCase):
    SINGLE = [{"name": "loopback", "ip": "127.0.0.1", "loopback": True}]
    MULTI = [
        {"name": "loopback", "ip": "127.0.0.1", "loopback": True},
        {"name": "eth0", "ip": "192.168.1.42", "loopback": False},
        {"name": "wlan0", "ip": "10.0.0.5", "loopback": False},
    ]

    def test_single_interface_skips_prompt(self):
        ui = FakeUI()
        self.assertEqual(setup_flow.choose_host(ui, interfaces=self.SINGLE), "127.0.0.1")
        self.assertEqual(ui.messages, [])

    def test_non_interactive_skips_prompt(self):
        ui = FakeUI(interactive=False)
        self.assertEqual(setup_flow.choose_host(ui, interfaces=self.MULTI), "127.0.0.1")
        self.assertEqual(ui.messages, [])

    def test_default_enter_picks_loopback(self):
        ui = FakeUI(answers=[""])
        self.assertEqual(setup_flow.choose_host(ui, interfaces=self.MULTI), "127.0.0.1")

    def test_select_specific_interface(self):
        ui = FakeUI(answers=["2"])
        self.assertEqual(setup_flow.choose_host(ui, interfaces=self.MULTI), "192.168.1.42")

    def test_select_all_interfaces(self):
        ui = FakeUI(answers=["4"])
        self.assertEqual(setup_flow.choose_host(ui, interfaces=self.MULTI), "0.0.0.0")

    def test_bind_auth_loopback_noop(self):
        ui = FakeUI()
        self.assertEqual(setup_flow.choose_bind_auth(ui, "127.0.0.1", env={}), ("127.0.0.1", {}))
        self.assertEqual(ui.messages, [])

    def test_bind_auth_respects_existing_env(self):
        ui = FakeUI()
        self.assertEqual(
            setup_flow.choose_bind_auth(ui, "198.51.100.10", env={"COLI_API_KEY": "secret"}),
            ("198.51.100.10", {}),
        )
        self.assertEqual(
            setup_flow.choose_bind_auth(ui, "198.51.100.10", env={"COLI_ALLOW_INSECURE_BIND": "1"}),
            ("198.51.100.10", {}),
        )
        self.assertEqual(ui.messages, [])

    def test_bind_auth_sets_api_key(self):
        ui = FakeUI(answers=["my-secret-key"])
        self.assertEqual(
            setup_flow.choose_bind_auth(ui, "198.51.100.10", env={}),
            ("198.51.100.10", {"COLI_API_KEY": "my-secret-key"}),
        )

    def test_bind_auth_confirm_insecure_bind(self):
        ui = FakeUI(answers=["", "y"])
        self.assertEqual(
            setup_flow.choose_bind_auth(ui, "198.51.100.10", env={}),
            ("198.51.100.10", {"COLI_ALLOW_INSECURE_BIND": "1"}),
        )

    def test_bind_auth_decline_falls_back_to_loopback(self):
        ui = FakeUI(answers=["", "n"])
        self.assertEqual(
            setup_flow.choose_bind_auth(ui, "198.51.100.10", env={}),
            ("127.0.0.1", {}),
        )

    def test_bind_auth_non_interactive_does_not_bypass(self):
        ui = FakeUI(interactive=False)
        self.assertEqual(
            setup_flow.choose_bind_auth(ui, "198.51.100.10", env={}),
            ("198.51.100.10", {}),
        )

    def test_invalid_then_valid(self):
        ui = FakeUI(answers=["abc", "9", "3"])
        self.assertEqual(setup_flow.choose_host(ui, interfaces=self.MULTI), "10.0.0.5")
        self.assertEqual(sum("type a number from 1 to 4" in m for m in ui.messages), 2)

    def test_run_environment_sets_allowed_hosts_for_wildcard(self):
        fam = SimpleNamespace(id="qwen36")
        env_all = setup_flow.run_environment("cpu", "/bin/engine", fam, {}, host="0.0.0.0")
        self.assertEqual(env_all.get("COLI_ALLOWED_HOSTS"), "*")
        env_lo = setup_flow.run_environment("cpu", "/bin/engine", fam, {}, host="127.0.0.1")
        self.assertNotIn("COLI_ALLOWED_HOSTS", env_lo)

    def test_detect_interfaces_windows_mock(self):
        fake = "Ethernet adapter Eth:\n   IPv4 Address. . . . . . . . . . . : 192.168.10.20\n"
        with mock.patch.object(setup_hw, "host_os", return_value="win32"), \
                mock.patch.object(setup_hw, "_run", return_value=fake):
            out = setup_hw.detect_interfaces()
        self.assertEqual(
            out,
            [
                {"name": "loopback", "ip": "127.0.0.1", "loopback": True},
                {"name": "Eth", "ip": "192.168.10.20", "loopback": False},
            ],
        )


class TestOriginAllowed(unittest.TestCase):
    def _handler(self, origin, host="127.0.0.1:8000", cors_origins=(), allowed_hosts=()):
        h = object.__new__(openai_server.APIHandler)
        h.headers = {"Origin": origin, "Host": host}
        h.server = SimpleNamespace(cors_origins=cors_origins, allowed_hosts=allowed_hosts)
        return h

    def test_rejects_unknown_origin_by_default(self):
        h = self._handler("https://proxy.example.com")
        self.assertFalse(h._origin_allowed("https://proxy.example.com"))

    def test_allows_origin_matching_host(self):
        h = self._handler("https://proxy.example.com", host="proxy.example.com")
        self.assertTrue(h._origin_allowed("https://proxy.example.com"))

    def test_allows_origin_in_allowed_hosts(self):
        h = self._handler("https://proxy.example.com", allowed_hosts=("proxy.example.com",))
        self.assertTrue(h._origin_allowed("https://proxy.example.com"))
        self.assertFalse(h._origin_allowed("https://other.example.com"))

    def test_allowed_hosts_wildcard_does_not_allow_other_origins(self):
        h = self._handler("https://evil.example", host="192.168.1.5:8000", allowed_hosts=("*",))
        self.assertFalse(h._origin_allowed("https://evil.example"))
        self.assertFalse(h._origin_allowed("http://*"))
        self.assertFalse(h._origin_allowed("null"))
        # the page this server serves, whatever address it was reached by
        self.assertTrue(h._origin_allowed("http://192.168.1.5:8000"))


if __name__ == "__main__":
    unittest.main()
