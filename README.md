# CNN Training Visualizer

An interactive web application that visualizes the training of a Convolutional Neural Network (CNN) in real-time. Watch forward passes, backpropagation, dropout effects, and weight updates as they happen.

## Features

- **Real-time CNN Training Visualization**: Watch the network learn step-by-step
- **Interactive Network Schematic**: 2D visualization of all layers and connections
- **Dropout Control**: Toggle dropout on/off and adjust rate to see its effects
- **Weight Update Visualization**: See how weights change with colored, thickness-scaled connections
- **Convergence Detection**: Automatic notification when the model converges
- **Adjustable Parameters**: Learning rate, target label, and dropout settings

## Local Development

### Prerequisites
- Python 3.8+
- pip

### Installation
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the server:
```bash
python server/app.py
```

3. Open your browser to `http://localhost:8000`

## AWS EC2 Deployment

### Step 1: Launch EC2 Instance
1. Go to AWS Console → EC2 → Launch Instance
2. Choose **Amazon Linux 2 AMI** (free tier eligible)
3. Select **t2.micro** (free tier) or larger instance
4. Configure Security Group:
   - Add rule: **HTTP** (Port 80)
   - Add rule: **Custom TCP** (Port 8000)
   - Add rule: **SSH** (Port 22) - for your IP only

### Step 2: Connect to Instance
```bash
# Download your key pair and connect
ssh -i your-key.pem ec2-user@your-instance-public-ip
```

### Step 3: Deploy Application
1. Upload files to EC2:
```bash
# From your local machine, copy files to EC2
scp -i your-key.pem -r . ec2-user@your-instance-public-ip:~/cnn-visualizer/
```

2. SSH into EC2 and run deployment:
```bash
ssh -i your-key.pem ec2-user@your-instance-public-ip
cd cnn-visualizer
chmod +x deploy.sh
./deploy.sh
```

### Step 4: Access Application
Open your browser to: `http://your-instance-public-ip:8000`

### Step 5: Optional - Domain & HTTPS
1. Point your domain to the EC2 instance
2. Use AWS Certificate Manager for SSL
3. Configure Application Load Balancer for port 80→8000

## File Structure
```
cnn-visualizer/
├── server/
│   └── app.py              # FastAPI backend
├── static/
│   ├── index.html          # Frontend HTML
│   ├── app.js              # Frontend JavaScript (TensorFlow.js)
│   └── style.css           # Styling
├── requirements.txt        # Python dependencies
├── deploy.sh              # AWS EC2 deployment script
└── README.md              # This file
```

## Usage
1. Click **Reset weights** to start fresh
2. Click **Play** to begin training
3. Adjust **Learning Rate** to see different convergence speeds
4. Toggle **Dropout** to observe regularization effects
5. Change **Label** to train on different target classes
6. Watch the network schematic for real-time weight updates

## Technical Details
- **Backend**: FastAPI (Python)
- **Frontend**: Vanilla JavaScript + TensorFlow.js
- **Model**: CNN with Conv2D, MaxPool, Dropout, Dense layers
- **Optimizer**: SGD with configurable learning rate
- **Visualization**: HTML5 Canvas for real-time rendering

## Troubleshooting

### EC2 Issues
- **Can't access port 8000**: Check security group rules
- **Service not starting**: Check logs with `sudo journalctl -u cnn-visualizer -f`
- **Permission denied**: Run `chmod +x deploy.sh` before executing

### Local Issues
- **Module not found**: Run `pip install -r requirements.txt`
- **Port already in use**: Change port in `server/app.py` or kill existing process

## License
MIT License - feel free to use and modify!
