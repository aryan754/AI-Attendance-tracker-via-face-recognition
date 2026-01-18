# Quick Start Installation Guide

## ⚡ Fast Installation (Recommended)

Since PyTorch can be large and slow to install, follow these steps:

### 1. Activate Virtual Environment
```bash
# Already exists in your project
.venv\Scripts\activate
```

### 2. Install Core Dependencies First
```bash
pip install Flask==3.0.0 opencv-python numpy pandas Pillow scikit-learn
```

### 3. Install PyTorch (Choose One Method)

**Option A: CPU-Only (Recommended for college demo - smaller & faster)**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Option B: Full PyTorch with CUDA (if you have NVIDIA GPU)**
```bash
pip install torch torchvision
```

### 4. Install Transformers
```bash
pip install transformers==4.35.0
```

### 5. Verify Installation
```bash
python -c "import torch; import transformers; print('✅ All dependencies installed!')"
```

## 🚀 Run the Application

```bash
python app.py
```

Then open: **http://127.0.0.1:5000**

## 📝 What Happens on First Run?

- ViT model (~350MB) will download automatically from Hugging Face
- This happens ONCE - model is cached locally
- Takes 2-5 minutes depending on internet speed
- You'll see: "Loading ViT model... this may take a moment"

## 🎯 Quick Test

1. **Register a Face**
   - Go to http://127.0.0.1:5000/register
   - Allow camera
   - Enter name and roll number
   - Capture and register

2. **Mark Attendance**
   - Go to http://127.0.0.1:5000/mark-attendance
   - Show your face
   - Click "Mark Attendance"
   - See success message with confidence%

3. **View Records**
   - Go to http://127.0.0.1:5000/view-attendance
   - See your attendance entry

## 🐛 Common Issues

### Issue: "torch not found"
**Solution:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Issue: "transformers not found"
**Solution:**
```bash
pip install transformers
```

### Issue: ViT model download is slow
**Solution:** Just wait - it's a one-time download. Grab a coffee ☕

### Issue: "No module named 'sklearn'"
**Solution:**
```bash
pip install scikit-learn
```

## 💡 Why ViT Instead of dlib?

✅ **No build tools required** - pure Python install  
✅ **Works on Windows without CMake**  
✅ **Better accuracy** with pre-trained ViT model  
✅ **Easy to install** - no compilation needed  
✅ **Cross-platform** - same code everywhere  

## 🎓 For College Demo

The ViT approach is perfect because:
- Faculty can understand "Google's Vision Transformer"
- No complex build setup
- Professional ML approach
- Actually uses state-of-the-art AI
- Easy to explain: "We use transformers for face recognition"

Enjoy your project! 🚀
