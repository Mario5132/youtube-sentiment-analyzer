import os
from googleapiclient.discovery import build
from textblob import TextBlob
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import pandas as pd

# Load environment variables
load_dotenv()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

# Initialize YouTube API client
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

def get_video_comments(video_id, max_comments=200):
    """Fetch comments from a YouTube video."""
    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=50,
            pageToken=next_page_token
        ).execute()

        for item in response["items"]:
            comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(comment)
            if len(comments) >= max_comments:
                break

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    return comments

def analyze_sentiment(comments):
    """Analyze sentiment of comments using TextBlob."""
    results = []
    pos, neg, neu = 0, 0, 0

    for comment in comments:
        blob = TextBlob(comment)
        polarity = blob.sentiment.polarity

        if polarity > 0:
            sentiment = "Positive"
            pos += 1
        elif polarity < 0:
            sentiment = "Negative"
            neg += 1
        else:
            sentiment = "Neutral"
            neu += 1

        results.append({"Comment": comment, "Polarity": polarity, "Sentiment": sentiment})

    # Save results to CSV
    df = pd.DataFrame(results)
    df.to_csv("youtube_comments_analysis.csv", index=False)
    print("\n📁 Results saved to 'youtube_comments_analysis.csv'")

    return pos, neg, neu

def show_pie_chart(pos, neg, neu):
    """Display a pie chart and bar chart of sentiment distribution."""
    labels = ["Positive", "Negative", "Neutral"]
    sizes = [pos, neg, neu]
    colors = ["#66b3ff", "#ff6666", "#ffcc99"]

    plt.figure(figsize=(10, 5))

    # Pie chart
    plt.subplot(1, 2, 1)
    plt.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=140, explode=(0.1, 0, 0))
    plt.title("Sentiment Distribution (Pie Chart)")

    # Bar chart
    plt.subplot(1, 2, 2)
    plt.bar(labels, sizes, color=colors)
    plt.title("Sentiment Count (Bar Chart)")
    plt.xlabel("Sentiment Type")
    plt.ylabel("Number of Comments")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    video_input = input("🎥 Enter YouTube Video URL or ID: ").strip()

    # ✅ Extract video ID from URL if needed
    if "youtube.com/watch?v=" in video_input:
        video_id = video_input.split("v=")[-1].split("&")[0]
    elif "youtu.be/" in video_input:
        video_id = video_input.split("youtu.be/")[-1].split("?")[0]
    else:
        video_id = video_input

    comments = get_video_comments(video_id)

    if not comments:
        print("⚠️ No comments found.")
    else:
        pos, neg, neu = analyze_sentiment(comments)
        show_pie_chart(pos, neg, neu)
