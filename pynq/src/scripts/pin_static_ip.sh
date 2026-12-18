#!/usr/bin/env bash
set -euo pipefail

# Pin persistent static IP on PYNQ-Z2 eth0 without DHCP timeout delay.
# Usage: sudo ./pin_static_ip.sh 192.168.2.99 pynq1
TARGET_IP="${1:-192.168.2.99}"
TARGET_HOST="${2:-pynq1}"

cp /etc/network/interfaces.d/eth0 /etc/network/interfaces.d/eth0.bak 2>/dev/null || true

cat <<EOF > /etc/network/interfaces.d/eth0
auto eth0
iface eth0 inet static
    address ${TARGET_IP}
    netmask 255.255.255.0
EOF

echo "${TARGET_HOST}" > /etc/hostname
if grep -q "127.0.1.1" /etc/hosts; then
    sed -i "s/^127\.0\.1\.1.*/127.0.1.1\t${TARGET_HOST}/" /etc/hosts
else
    echo -e "127.0.1.1\t${TARGET_HOST}" >> /etc/hosts
fi

echo "Pinned eth0 static IP to ${TARGET_IP}/24 and hostname to ${TARGET_HOST}."
cat /etc/network/interfaces.d/eth0
