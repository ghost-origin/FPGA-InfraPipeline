import pathlib
import sys
import paramiko


def main() -> None:
    host = sys.argv[1] if len(sys.argv) > 1 else "192.168.2.99"
    pub = pathlib.Path(r"C:\Users\77665\.ssh\id_ed25519_pynq.pub").read_text(encoding="utf-8").strip()

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, username="xilinx", password="xilinx", timeout=10)

    cmd = f"""
set -e
mkdir -p ~/.ssh && chmod 700 ~/.ssh
grep -qF "{pub}" ~/.ssh/authorized_keys 2>/dev/null || echo "{pub}" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
echo "=== HOSTNAME & OS ==="
hostname
head -n 4 /etc/os-release
uname -a
echo "=== RAM & DISK ==="
free -m
df -h /
echo "=== TOOLCHAIN ==="
g++ --version | head -n 1
python3 --version
python3 -c "import pynq; print('pynq:', pynq.__version__)" 2>&1 || true
echo "=== NETWORK ==="
ip -4 addr show eth0
ls -la /etc/network/interfaces /etc/network/interfaces.d/ /etc/netplan/ 2>/dev/null || true
cat /etc/network/interfaces.d/eth0 2>/dev/null || true
cat /etc/network/interfaces 2>/dev/null || true
"""
    _, out, err = client.exec_command(cmd)
    print(out.read().decode(errors="replace"))
    err_s = err.read().decode(errors="replace").strip()
    if err_s:
        print("STDERR:", err_s)
    client.close()


if __name__ == "__main__":
    main()
