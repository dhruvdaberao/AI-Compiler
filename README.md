# AI Compiler Pipeline - User & Hosting Guide

This guide explains how to install, use, and host the AI Compiler Pipeline project.

## 📌 Prerequisites
- **Python 3.8+** installed on your system.
- **Git** (optional, for cloning).

## 🚀 Installation

1.  **Clone or Download the Repository**
    ```bash
    git clone https://github.com/dhruvdaberao/AI-Compiler.git
    cd "AI Compiler Pipeline"
    ```

2.  **Install Dependencies**
    We use `flask` for the web server and `numpy` for the math engine.
    ```bash
    pip install -r requirements.txt
    ```

## 💻 How to Use

### 1. Web Interface (Recommended)
This provides a visual interface to input tensors and see the compiler outputs.

**Run the Server:**
```bash
python frontend/app.py
```
**Access:**
Open your browser and navigate to: [http://localhost:8080](http://localhost:8080)

**Usage:**
- Enter comma-separated float values (e.g., `1.0, 0.5, -2, ...`).
- Click "Compile & Execute".
- View the "Graph Statistics" to see optimization gains.
- Check "Target Code Generation" for the simulated C/Assembly output.

### 2. Command Line Interface (CLI)
Run the pipeline directly in your terminal with random inputs.
```bash
python main.py
```

## 🌐 Hosting & Deployment guide

### Option 1: Local Network Hosting (LAN)
To make the web interface accessible to other devices on your Wi-Fi:

1.  Open `frontend/app.py`.
2.  Change the bottom line from:
    ```python
    app.run(debug=True, port=8080)
    ```
    To:
    ```python
    app.run(host='0.0.0.0', port=8080)
    ```
3.  Run the app: `python frontend/app.py`
4.  Find your computer's IP address (run `ipconfig` on Windows or `ifconfig` on Mac/Linux).
5.  On another device (phone/laptop), visit `http://YOUR_IP_ADDRESS:8080`.

### Option 2: Cloud Hosting (e.g., Render/Heroku)
This project is ready for cloud deployment.

1.  **Create a `Procfile`** (for Heroku/Render):
    Create a file named `Procfile` (no extension) in the root folder with this content:
    ```
    web: python frontend/app.py
    ```

2.  **Update Port Configuration**:
    Cloud providers assign dynamic ports. Update `frontend/app.py` to use the environment variable:
    ```python
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
    ```

3.  **Push to GitHub**:
    Ensure your code is pushed to your repository.

4.  **Connect to Cloud Provider**:
    - Go to [Render.com](https://render.com) or Heroku.
    - Create a "New Web Service".
    - Connect your GitHub repo.
    - Set the "Build Command" to: `pip install -r requirements.txt`
    - Set the "Start Command" to: `python frontend/app.py`

## 📂 Project Structure Overview
- `compiler/`: Contains the core logic (Parsing -> Optimization -> Code Gen).
- `frontend/`: Contains the Flask web server and HTML templates.
- `main.py`: CLI entry point.
- `documentation.txt`: **CRITICAL FILE** - Contains detailed architecture, future scope, challenges, and **50 Interview Questions & Answers**.
