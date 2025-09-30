import streamlit as st
import anthropic
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import pandas as pd
import re
import time

# Page configuration
st.set_page_config(
    page_title="YouTube Sentiment Analysis",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube Comment Sentiment Analysis")
st.markdown("Analyze the sentiment of YouTube video comments using Claude AI")

# Sidebar for API keys
with st.sidebar:
    st.header("⚙️ Configuration")
    youtube_api_key = st.text_input("YouTube API Key", type="password", help="Get your API key from Google Cloud Console")
    anthropic_api_key = st.text_input("Anthropic API Key", type="password", help="Get your API key from Anthropic Console")
    
    st.markdown("---")
    st.markdown("### How to get API keys:")
    st.markdown("**YouTube API:**")
    st.markdown("1. Go to [Google Cloud Console](https://console.cloud.google.com/)")
    st.markdown("2. Create a project and enable YouTube Data API v3")
    st.markdown("3. Create credentials (API Key)")
    
    st.markdown("**Anthropic API:**")
    st.markdown("1. Go to [Anthropic Console](https://console.anthropic.com/)")
    st.markdown("2. Generate an API key")

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    video_url = st.text_input("Enter YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")

with col2:
    max_comments = st.number_input("Max Comments", min_value=10, max_value=500, value=100, step=10)

def extract_video_id(url):
    """Extract video ID from YouTube URL"""
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([^&\n?]*)',
        r'youtube\.com\/embed\/([^&\n?]*)',
        r'youtube\.com\/v\/([^&\n?]*)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def fetch_youtube_comments(video_id, api_key, max_results=100):
    """Fetch comments from YouTube video"""
    try:
        youtube = build('youtube', 'v3', developerKey=api_key)
        
        comments = []
        request = youtube.commentThreads().list(
            part='snippet',
            videoId=video_id,
            maxResults=min(100, max_results),
            textFormat='plainText'
        )
        
        while request and len(comments) < max_results:
            response = request.execute()
            
            for item in response['items']:
                comment = item['snippet']['topLevelComment']['snippet']
                comments.append({
                    'author': comment['authorDisplayName'],
                    'text': comment['textDisplay'],
                    'likes': comment['likeCount'],
                    'published': comment['publishedAt']
                })
            
            if 'nextPageToken' in response and len(comments) < max_results:
                request = youtube.commentThreads().list(
                    part='snippet',
                    videoId=video_id,
                    pageToken=response['nextPageToken'],
                    maxResults=min(100, max_results - len(comments)),
                    textFormat='plainText'
                )
            else:
                break
        
        return comments[:max_results]
    
    except HttpError as e:
        st.error(f"YouTube API Error: {e}")
        return None

def analyze_sentiment_batch(comments, api_key):
    """Analyze sentiment of comments using Claude"""
    client = anthropic.Anthropic(api_key=api_key)
    
    # Prepare batch of comments for analysis
    comments_text = "\n\n".join([f"Comment {i+1}: {c['text']}" for i, c in enumerate(comments)])
    
    prompt = f"""Analyze the sentiment of the following YouTube comments. For each comment, provide:
1. Sentiment classification (Positive, Negative, Neutral, or Mixed)
2. A brief explanation (one sentence)

Comments:
{comments_text}

Provide your analysis in this exact format for each comment:
Comment [number]: [Sentiment] - [Brief explanation]

Be concise and analyze all comments."""

    try:
        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=4096,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        return message.content[0].text
    
    except Exception as e:
        st.error(f"Anthropic API Error: {e}")
        return None

def parse_sentiment_results(analysis_text, num_comments):
    """Parse Claude's sentiment analysis results"""
    results = []
    lines = analysis_text.strip().split('\n')
    
    for line in lines:
        if line.strip() and 'Comment' in line:
            # Extract sentiment
            sentiment = 'Neutral'
            if 'Positive' in line:
                sentiment = 'Positive'
            elif 'Negative' in line:
                sentiment = 'Negative'
            elif 'Mixed' in line:
                sentiment = 'Mixed'
            
            # Extract explanation (after the dash)
            explanation = ''
            if ' - ' in line:
                explanation = line.split(' - ', 1)[1].strip()
            
            results.append({
                'sentiment': sentiment,
                'explanation': explanation
            })
    
    # Ensure we have results for all comments
    while len(results) < num_comments:
        results.append({'sentiment': 'Neutral', 'explanation': 'Analysis unavailable'})
    
    return results[:num_comments]

# Analyze button
if st.button("🔍 Analyze Comments", type="primary"):
    if not youtube_api_key or not anthropic_api_key:
        st.error("Please provide both API keys in the sidebar")
    elif not video_url:
        st.error("Please enter a YouTube video URL")
    else:
        video_id = extract_video_id(video_url)
        
        if not video_id:
            st.error("Invalid YouTube URL. Please check the URL and try again.")
        else:
            with st.spinner("Fetching comments from YouTube..."):
                comments = fetch_youtube_comments(video_id, youtube_api_key, max_comments)
            
            if comments:
                st.success(f"✅ Fetched {len(comments)} comments")
                
                # Analyze comments in batches
                batch_size = 20  # Analyze 20 comments at a time
                all_sentiments = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i in range(0, len(comments), batch_size):
                    batch = comments[i:i+batch_size]
                    status_text.text(f"Analyzing comments {i+1} to {min(i+batch_size, len(comments))}...")
                    
                    analysis = analyze_sentiment_batch(batch, anthropic_api_key)
                    
                    if analysis:
                        batch_sentiments = parse_sentiment_results(analysis, len(batch))
                        all_sentiments.extend(batch_sentiments)
                    
                    progress_bar.progress(min(i + batch_size, len(comments)) / len(comments))
                    time.sleep(0.5)  # Rate limiting
                
                progress_bar.empty()
                status_text.empty()
                
                # Combine comments with sentiment analysis
                for i, comment in enumerate(comments):
                    if i < len(all_sentiments):
                        comment.update(all_sentiments[i])
                
                df = pd.DataFrame(comments)
                
                # Display summary statistics
                st.markdown("---")
                st.header("📊 Sentiment Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                sentiment_counts = df['sentiment'].value_counts()
                
                with col1:
                    st.metric("Positive", sentiment_counts.get('Positive', 0))
                with col2:
                    st.metric("Negative", sentiment_counts.get('Negative', 0))
                with col3:
                    st.metric("Neutral", sentiment_counts.get('Neutral', 0))
                with col4:
                    st.metric("Mixed", sentiment_counts.get('Mixed', 0))
                
                # Display detailed results
                st.markdown("---")
                st.header("💬 Detailed Analysis")
                
                # Filter options
                sentiment_filter = st.multiselect(
                    "Filter by sentiment:",
                    options=['Positive', 'Negative', 'Neutral', 'Mixed'],
                    default=['Positive', 'Negative', 'Neutral', 'Mixed']
                )
                
                filtered_df = df[df['sentiment'].isin(sentiment_filter)]
                
                # Display comments
                for idx, row in filtered_df.iterrows():
                    sentiment_emoji = {
                        'Positive': '😊',
                        'Negative': '😞',
                        'Neutral': '😐',
                        'Mixed': '🤔'
                    }
                    
                    with st.expander(f"{sentiment_emoji.get(row['sentiment'], '💬')} {row['author']} - {row['sentiment']}"):
                        st.write(f"**Comment:** {row['text']}")
                        st.write(f"**Analysis:** {row['explanation']}")
                        st.write(f"**Likes:** {row['likes']} | **Published:** {row['published'][:10]}")
                
                # Download results
                st.markdown("---")
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"youtube_sentiment_analysis_{video_id}.csv",
                    mime="text/csv"
                )
            else:
                st.error("Failed to fetch comments. Please check your API key and video URL.")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit, YouTube Data API v3, and Claude AI by Anthropic")