# Deploying Byomkesh Bot on AWS EC2

## 1. Launch EC2 Instance

- Go to AWS Console > EC2 > Launch Instance
- **AMI**: Ubuntu 22.04 LTS
- **Instance type**: `t3.small` (2GB RAM, recommended) or `t2.micro` (free tier, 1GB)
- **Security group**: Allow ports 22 (SSH), 80 (HTTP), 443 (HTTPS)
- **Storage**: 20GB gp3
- Download the `.pem` key file

## 2. SSH Into the Instance

```bash
chmod 400 your-key.pem
ssh -i your-key.pem ubuntu@<EC2-PUBLIC-IP>
```

## 3. Install Docker

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y docker.io docker-compose-v2 nginx certbot python3-certbot-nginx
sudo systemctl enable docker
sudo usermod -aG docker ubuntu
# Log out and back in for group change to take effect
exit
```

## 4. Clone and Build

```bash
ssh -i your-key.pem ubuntu@<EC2-PUBLIC-IP>
git clone https://github.com/YOUR_USERNAME/byomkesh-bot.git
cd byomkesh-bot

# Create .env file with your API key
echo "GEMINI_API_KEY=your_key_here" > .env

# Build and run
docker build -t byomkesh .
docker run -d --name byomkesh \
  -p 8000:8000 \
  --env-file .env \
  --restart unless-stopped \
  byomkesh
```

## 5. Setup Nginx Reverse Proxy

```bash
# Copy nginx config (replace bot.yourdomain.com with your actual subdomain)
sudo cp deploy/nginx.conf /etc/nginx/sites-available/byomkesh
sudo ln -s /etc/nginx/sites-available/byomkesh /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

## 6. Point Your Domain

In your domain's DNS settings, add an A record:
- **Type**: A
- **Name**: bot (or whatever subdomain you want)
- **Value**: Your EC2 instance's public IP
- **TTL**: 300

Wait a few minutes for DNS propagation.

## 7. Enable HTTPS (Free SSL with Let's Encrypt)

```bash
sudo certbot --nginx -d bot.yourdomain.com
# Follow the prompts, select "redirect HTTP to HTTPS"
```

Certbot auto-renews. Your site is now live at `https://bot.yourdomain.com`.

## Managing the App

```bash
# View logs
docker logs -f byomkesh

# Restart
docker restart byomkesh

# Update code
cd byomkesh-bot
git pull
docker build -t byomkesh .
docker stop byomkesh && docker rm byomkesh
docker run -d --name byomkesh -p 8000:8000 --env-file .env --restart unless-stopped byomkesh
```

## Running Locally (for testing)

```bash
# Install dependencies
pip install -r requirements.txt

# Run the web server
uvicorn web.app:app --reload --port 8000

# Open http://localhost:8000
```
