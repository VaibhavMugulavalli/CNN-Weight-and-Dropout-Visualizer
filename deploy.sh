#!/bin/bash

# CNN Visualizer Deployment Script for AWS EC2
# Run this script on your EC2 instance

echo "Starting CNN Visualizer deployment..."

# Update system packages
sudo yum update -y

# Install Python 3 and pip
sudo yum install -y python3 python3-pip

# Install required packages
pip3 install fastapi uvicorn

# Create application directory
mkdir -p /home/ec2-user/cnn-visualizer
cd /home/ec2-user/cnn-visualizer

# Copy application files (you'll need to upload these)
# The files should be in the same directory as this script

# Set permissions
chmod +x server/app.py

# Create systemd service for auto-start
sudo tee /etc/systemd/system/cnn-visualizer.service > /dev/null <<EOF
[Unit]
Description=CNN Visualizer
After=network.target

[Service]
Type=simple
User=ec2-user
WorkingDirectory=/home/ec2-user/cnn-visualizer
ExecStart=/usr/bin/python3 server/app.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Enable and start the service
sudo systemctl daemon-reload
sudo systemctl enable cnn-visualizer
sudo systemctl start cnn-visualizer

echo "Deployment complete!"
echo "Check status with: sudo systemctl status cnn-visualizer"
echo "View logs with: sudo journalctl -u cnn-visualizer -f"
