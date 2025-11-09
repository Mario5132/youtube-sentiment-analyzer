import os
import pandas as pd
import streamlit as st
from googleapiclient.discovery import build
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from datetime import datetime

# ---------- LOAD API KEY ----------
load_dotenv()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

# ---------- SENTIMENT ANALYZER ----------
vader_analyzer = SentimentIntensityAnalyzer()

# ---------- STREAMLIT PAGE CONFIG ----------
st.set_page_config(page_title="YouTube Sentiment Analyzer", layout="wide", page_icon="📊")

# ---------- PROFESSIONAL DARK THEME AND WHITE TEXT ----------
st.markdown("""
    <style>
    /* Entire page background */
    .stApp {
        background: linear-gradient(135deg, #1f1f1f, #121212);
        color: #ffffff;
        font-family: 'Segoe UI', sans-serif;
    }

    /* Headers and markdown text */
    h1, h2, h3, h4, label, .stMarkdown p {
        color: #ffffff;
    }

    /* Metrics cards */
    .card {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.5);
        text-align: center;
        margin-bottom: 10px;
        color: white;
    }

    /* Table styling */
    .dataframe tbody tr:nth-child(even) {
        background-color: #1a1a1a;
    }
    .dataframe thead {
        background-color: #2a2a2a;
        color: white;
    }

    /* Input label text visible */
    label, .stTextInput label, .stSlider label {
        color: white;
    }

    /* Buttons */
    div.stButton > button {
        color: #ffffff;
        background-color: #333333;
        border: 1px solid #ffffff;
    }
    div.stButton > button:hover {
        background-color: #444444;
        color: #ffffff;
    }

    /* CSV download button text */
    .stDownloadButton > button {
        color: white;
        background-color: #333333;
        border: 1px solid white;
    }
    .stDownloadButton > button:hover {
        background-color: #444444;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- FUNCTIONS ----------
def get_video_metadata(video_id):
    response = youtube.videos().list(part="snippet", id=video_id).execute()
    if response["items"]:
        snippet = response["items"][0]["snippet"]
        return snippet["title"], snippet["thumbnails"]["high"]["url"]
    return None, None

def get_video_comments(video_id, max_comments=200):
    comments, next_page_token = [], None
    while len(comments) < max_comments:
        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=50,
            pageToken=next_page_token
        ).execute()
        for item in response["items"]:
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "author": snippet["authorDisplayName"],
                "text": snippet["textDisplay"],
                "likes": snippet["likeCount"],
                "publishedAt": snippet["publishedAt"]
            })
            if len(comments) >= max_comments:
                break
        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break
    return pd.DataFrame(comments)

def analyze_comments(df):
    df["TextBlob_Polarity"] = df["text"].apply(lambda x: TextBlob(x).sentiment.polarity)
    df["VADER_Score"] = df["text"].apply(lambda x: vader_analyzer.polarity_scores(x)["compound"])
    df["Combined_Score"] = (df["TextBlob_Polarity"] + df["VADER_Score"])/2
    df["Sentiment"] = df["Combined_Score"].apply(lambda x: "Positive" if x>0.05 else "Negative" if x<-0.05 else "Neutral")
    df["publishedAt"] = pd.to_datetime(df["publishedAt"])
    return df

def plot_sentiment_charts(df):
    counts = df['Sentiment'].value_counts()
    labels = ['Positive', 'Negative', 'Neutral']
    values = [counts.get(label, 0) for label in labels]
    colors = ["#00e676", "#ff1744", "#ffeb3b"]

    # Pie chart
    fig_pie = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        marker=dict(colors=colors, line=dict(color='#121212', width=2)),
        hoverinfo='label+percent+value',
        textinfo='label+value'
    )])
    fig_pie.update_layout(title_text="Sentiment Distribution", title_font_color="white",
                          paper_bgcolor='#121212', font=dict(color='white'))
    st.plotly_chart(fig_pie, use_container_width=True)

    # Bar chart
    fig_bar = go.Figure(data=[go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=values,
        textposition='auto'
    )])
    fig_bar.update_layout(title_text="Sentiment Counts", title_font_color="white",
                          xaxis_title="Sentiment", yaxis_title="Count",
                          xaxis=dict(showgrid=False, color="white", title_font=dict(color="white")),
                          yaxis=dict(showgrid=False, color="white", title_font=dict(color="white")),
                          paper_bgcolor='#121212', plot_bgcolor='#121212', font=dict(color='white'))
    st.plotly_chart(fig_bar, use_container_width=True)

def plot_sentiment_trend(df):
    trend_df = df.groupby([df["publishedAt"].dt.date, "Sentiment"]).size().unstack(fill_value=0).reset_index()
    fig = go.Figure()
    for sentiment, color in zip(["Positive","Neutral","Negative"], ["#00e676","#ffeb3b","#ff1744"]):
        if sentiment in trend_df:
            fig.add_trace(go.Scatter(
                x=trend_df["publishedAt"], y=trend_df[sentiment],
                mode='lines+markers', name=sentiment, line=dict(color=color)
            ))
    fig.update_layout(title="Sentiment Trend Over Time", title_font_color="white",
                      xaxis_title="Date", yaxis_title="Number of Comments",
                      xaxis=dict(color="white", title_font=dict(color="white"), showgrid=False),
                      yaxis=dict(color="white", title_font=dict(color="white"), showgrid=False),
                      paper_bgcolor='#121212', plot_bgcolor='#121212', font=dict(color='white'))
    st.plotly_chart(fig, use_container_width=True)

def generate_wordcloud(text, title):
    if text.strip()=="":
        return
    wc = WordCloud(width=800, height=400, background_color='#121212', colormap='spring').generate(text)
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    st.pyplot(plt)
    st.markdown(f"<h4 style='color:white'>{title}</h4>", unsafe_allow_html=True)

def show_top_comments(df):
    top_liked = df.sort_values(by="likes", ascending=False).head(5)
    st.markdown("<h4 style='color:white'>Top 5 Most Liked Comments</h4>", unsafe_allow_html=True)
    for _, row in top_liked.iterrows():
        st.markdown(f"💬 <b>{row['author']}</b> ({row['likes']} likes): {row['text']}", unsafe_allow_html=True)

# ---------- APP ----------
st.markdown("<h1 style='color:white'>📊 YouTube Comment Sentiment Analyzer</h1>", unsafe_allow_html=True)

video_input = st.text_input("Enter YouTube Video URL or ID:")
max_comments = st.slider("Number of comments to fetch:", 50, 500, 100, 50)

if st.button("Analyze"):
    if not video_input:
        st.error("Please enter a valid YouTube URL or ID.")
    else:
        video_id = video_input.split("v=")[-1].split("&")[0] if "youtube.com" in video_input else video_input.split("youtu.be/")[-1].split("?")[0] if "youtu.be" in video_input else video_input
        with st.spinner("Fetching video data and comments..."):
            title, thumbnail = get_video_metadata(video_id)
            df_comments = get_video_comments(video_id, max_comments)
            
            if df_comments.empty:
                st.error("No comments found.")
            else:
                st.markdown(f"### 🎬 {title}", unsafe_allow_html=True)
                if thumbnail:
                    st.image(thumbnail)
                
                df = analyze_comments(df_comments)
                
                # Metrics cards
                counts = df['Sentiment'].value_counts()
                pos = counts.get('Positive',0)
                neg = counts.get('Negative',0)
                neu = counts.get('Neutral',0)
                total = len(df)
                sentiment_score = round((pos - neg)/total,2)
                
                col1, col2, col3, col4 = st.columns(4)
                for col, val, emoji, label in zip([col1,col2,col3,col4],[pos,neu,neg,sentiment_score],["😊","😐","😡","📊"],["Positive","Neutral","Negative","Score"]):
                    col.markdown(f"<div class='card'><h3>{emoji} {label}<br>{val}</h3></div>", unsafe_allow_html=True)
                
                # Charts
                plot_sentiment_charts(df)
                plot_sentiment_trend(df)
                
                # Word Clouds
                st.markdown('<h3 style="color:white">🌐 Word Clouds by Sentiment</h3>', unsafe_allow_html=True)
                for sentiment in ["Positive","Neutral","Negative"]:
                    subset = df[df['Sentiment']==sentiment]
                    if not subset.empty:
                        generate_wordcloud(" ".join(subset['text']), f"{sentiment} Word Cloud")
                
                # Download CSV
                st.download_button("Download CSV", df.to_csv(index=False).encode(), "youtube_sentiment.csv", "text/csv")
                
                # Sample Comments
                st.markdown('<h3 style="color:white">💬 Sample Comments</h3>', unsafe_allow_html=True)
                st.dataframe(df.head(10))
                
                # Single Comment Analysis
                user_comment = st.text_input("Analyze a single comment:")
                if user_comment:
                    polarity = (TextBlob(user_comment).sentiment.polarity + vader_analyzer.polarity_scores(user_comment)["compound"])/2
                    sentiment = "Positive" if polarity>0.05 else "Negative" if polarity<-0.05 else "Neutral"
                    st.markdown(f"<h4 style='color:white'>Predicted Sentiment: <b>{sentiment}</b></h4>", unsafe_allow_html=True)
                
                # Top Comments
                show_top_comments(df)
