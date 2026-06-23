# 🚀 NeuralRetail — Deployment Guide

## Option 1: Streamlit Cloud (Recommended — Free)

### Prerequisites
- GitHub account
- Streamlit account (free at share.streamlit.io)

### Steps

**1. Push to GitHub**
```bash
# Create a new public or private GitHub repo, then:
git init
git add .
git commit -m "Initial NeuralRetail commit"
git remote add origin https://github.com/YOUR_USERNAME/neuralretail.git
git push -u origin main
```

**2. Deploy on Streamlit Cloud**
1. Visit https://share.streamlit.io
2. Click **"New app"**
3. Connect your GitHub account
4. Select repo: `neuralretail`
5. Branch: `main`
6. Main file path: `app.py`
7. Click **"Deploy!"**

Streamlit Cloud will:
- Install `requirements.txt` automatically
- Assign a public URL: `https://your-app.streamlit.app`
- Auto-redeploy on every `git push`

---

## Option 2: Local Development

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Visit: http://localhost:8501

---

## Option 3: Render (Free Tier)

1. Create a `Procfile` in root:
   ```
   web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
   ```

2. Push to GitHub
3. Create free Web Service on https://render.com
4. Set Build Command: `pip install -r requirements.txt`
5. Set Start Command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`

---

## Troubleshooting

| Issue | Fix |
|---|---|
| Prophet install fails | App auto-falls back to Exponential Smoothing |
| Slow first load | Normal — model training takes 15–40 sec on first run; cached after |
| Excel upload fails | Ensure `openpyxl` is installed; try CSV instead |
| Missing CustomerID column | Check column names match exactly (case-sensitive) |

---

## Environment Variables (Optional)

None required. The app runs fully self-contained.

---

*Last updated: 2024*
