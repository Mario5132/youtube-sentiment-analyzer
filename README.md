# 📊 YouTube Comment Sentiment Analyzer

This Streamlit web app fetches YouTube comments and performs sentiment analysis using **TextBlob** and **VADER**.  
Visualize comment sentiment with charts and word clouds, and export results as CSV.

## 🚀 Features
- Fetch up to 500 YouTube comments using the YouTube Data API
- Analyze comments for **positive, negative, and neutral** sentiment
- Interactive charts: Pie, Bar, and Trend
- Word clouds for each sentiment category
- Export analyzed comments to CSV

## 🧠 Tech Stack
- Python, Streamlit  
- Google API Client  
- TextBlob, VADER, WordCloud  
- Plotly, Matplotlib, Pandas  
- python-dotenv  

## ⚙️ Setup
## 1. Clone the repository:

```bash
git clone https://github.com/Mario5132/youtube-sentiment-analyzer.git
cd youtube-sentiment-analyzer
```

## 2.Create and activate a virtual environment:

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```
**macOS/Linux:**
```
python3 -m venv .venv
source .venv/bin/activate
```

## 3.Install dependencies:
```
pip install -r requirements.txt
```

## 4. Add your YouTube API key:
Create a .env file in the project root:
```
YOUTUBE_API_KEY=your_api_key_here
```

## 5.Run the app:
```
streamlit run app_streamlit.py
```

## 🖼️ Usage

Enter a YouTube video URL or Video ID

Click Analyze Comments

View sentiment breakdown, charts, and word clouds

Optionally, export results as CSV

## 📂 Project Structure
```
youtube-sentiment-analyzer/
│
├─ app_streamlit.py       # Streamlit app
├─ analyzer.py            # Sentiment analysis functions
├─ requirements.txt       # Python dependencies
├─ .env                   # Environment variables (API key)
└─ README.md
```

## 📜 License
This project is licensed under the MIT License.

Made with ❤️ by Mario5132



