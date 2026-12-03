#!/bin/bash
# Oracle Cloud Free Tier - ARM VM setup script
# Run this on a fresh Ubuntu 22.04+ ARM instance
set -e

echo "=== OrderBlock Clone - Oracle Cloud Setup ==="

# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER

# Install docker-compose plugin
sudo apt-get install -y docker-compose-plugin

# Open port 8000 (Oracle Cloud needs both iptables AND security list)
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8000 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save

echo ""
echo "=== Docker installed. Log out and back in, then: ==="
echo ""
echo "  cd orderblock-clone"
echo "  docker compose up -d --build"
echo ""
echo "=== IMPORTANT: Also open ports in Oracle Cloud Console ==="
echo "  Networking > Virtual Cloud Networks > your VCN > Security Lists"
echo "  Add Ingress Rule: Source 0.0.0.0/0, TCP, Port 8000"
echo ""
echo "  Your app will be at: http://<your-public-ip>:8000"
echo ""
