# app.py
"""
Run an emotion detection AI app with a polished UI using Gradio.
It loads the emotion model saved by train_model.py and predicts emotions like happy, sad, angry, etc.
"""
from __future__ import annotations

import os
from typing import Dict, Tuple
import joblib
import gradio as gr 

HERE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(HERE, "models", "emotion.joblib")

if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        "Emotion model file not found.\n"
        "Please run:  python train_model.py\n"
        f"Expected at: {MODEL_PATH}"
    )

print("Loading emotion detection model...")
model = joblib.load(MODEL_PATH)  # scikit-learn Pipeline
print("Model loaded successfully!")

# Emotion emoji mapping
EMOTION_EMOJIS = {
    "happy": "😊",
    "sad": "😢", 
    "angry": "😠",
    "excited": "🤩",
    "worried": "😰",
    "neutral": "😐"
}

def predict_emotion(text: str) -> Tuple[Dict[str, float], str]:
    """
    Predict emotion and return both probabilities and a formatted analysis.
    """
    text = (text or "").strip()
    if not text:
        # Return empty results for empty input
        classes = getattr(model, "classes_", ["happy", "sad", "angry", "excited", "worried", "neutral"])
        empty_probs = {c: 0.0 for c in classes}
        return empty_probs, "Please enter some text to analyze emotions."

    # Predict probabilities
    try:
        probs = model.predict_proba([text])[0]
        classes = list(model.classes_)
        prob_dict = {cls: float(prob) for cls, prob in zip(classes, probs)}
        
        # Get the predicted class and confidence
        predicted_emotion = classes[probs.argmax()]
        confidence = max(probs)
        
        # Create analysis text with confidence level
        if confidence > 0.7:
            confidence_level = "Very High"
            strength_emoji = "🔥"
        elif confidence > 0.5:
            confidence_level = "High"  
            strength_emoji = "💪"
        elif confidence > 0.35:
            confidence_level = "Medium"
            strength_emoji = "👍"
        else:
            confidence_level = "Low"
            strength_emoji = "🤷"
            
        emotion_emoji = EMOTION_EMOJIS.get(predicted_emotion, "🤔")
        
        # Get top 3 emotions
        sorted_emotions = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:3]
        
        analysis = f"""
**Primary Emotion:** {predicted_emotion.capitalize()} {emotion_emoji}
**Confidence:** {confidence:.1%} ({confidence_level}) {strength_emoji}

**Top 3 Emotions Detected:**
"""
        
        for i, (emotion, prob) in enumerate(sorted_emotions, 1):
            emoji = EMOTION_EMOJIS.get(emotion, "🤔")
            analysis += f"{i}. {emotion.capitalize()} {emoji}: {prob:.1%}\n"
            
        # Add interpretation
        analysis += f"\n**Interpretation:**\n"
        if confidence > 0.6:
            analysis += f"The text clearly expresses {predicted_emotion} emotions."
        elif confidence > 0.4:
            analysis += f"The text shows signs of {predicted_emotion}, with some mixed emotional elements."
        else:
            analysis += "The emotional tone is mixed or unclear - multiple emotions may be present."
        
        return prob_dict, analysis.strip()
        
    except Exception as e:
        # Fallback if something goes wrong
        classes = getattr(model, "classes_", ["happy", "sad", "angry", "excited", "worried", "neutral"])
        fallback_probs = {cls: 1.0/len(classes) for cls in classes}
        error_msg = f"Error during emotion prediction: {str(e)}"
        return fallback_probs, error_msg

def predict(text: str) -> Dict[str, float]:
    """Simple prediction function for the main interface."""
    prob_dict, _ = predict_emotion(text)
    return prob_dict

def analyze(text: str) -> str:
    """Analysis function for the detailed output."""
    _, analysis = predict_emotion(text)
    return analysis

# Enhanced examples covering all emotions
EXAMPLES = [
    ["I just got promoted at work! This is the best day ever!"],
    ["I miss my grandfather so much. It's been hard since he passed away."],
    ["I can't believe they gave my promotion to someone with less experience!"],
    ["I can't sleep because tomorrow is my first day at my dream job!"],
    ["I'm really anxious about the medical test results I'm waiting for."],
    ["The meeting is scheduled for 3 PM in conference room B."],
    ["My daughter took her first steps today and I couldn't be more proud!"],
    ["Going through a difficult breakup and everything reminds me of them."],
    ["My neighbor keeps playing loud music at 2 AM despite complaints!"],
    ["Only two more days until my wedding! I can barely contain myself!"],
    ["My teenage daughter hasn't come home yet and won't answer her phone."],
    ["I need to pick up groceries on my way home from work today."],
    ["The sunrise this morning was breathtaking. Nature fills me with joy."],
    ["I feel like I'm disappointing everyone around me lately."],
    ["Politicians keep making promises they have no intention of keeping!"],
    ["Can't wait to see my college friends at our reunion next week!"],
]

# App configuration
TITLE = "🎭 AI Emotion Detector"
DESCRIPTION = """
**Detect emotions in any text!** 

This AI can identify six different emotional states:
- 😊 **Happy** - Joy, contentment, satisfaction
- 😢 **Sad** - Sorrow, melancholy, grief  
- 😠 **Angry** - Frustration, rage, irritation
- 🤩 **Excited** - Enthusiasm, anticipation, thrill
- 😰 **Worried** - Anxiety, concern, stress
- 😐 **Neutral** - Calm, factual, emotionally balanced

*Try the examples below or enter your own text to see what emotions it expresses!*
"""

ARTICLE = """
### How It Works
This emotion detection system uses:
- **Advanced text analysis** to identify emotional keywords and patterns
- **Machine learning classification** trained on realistic emotional expressions
- **Multi-class prediction** that can detect subtle emotional nuances
- **Confidence scoring** to show how certain the prediction is

### Model Details
- **Training Data**: 120 realistic examples covering all 6 emotions
- **Features**: Analyzes word patterns, phrases, and emotional indicators  
- **Accuracy**: Optimized for real-world emotional expression
- **Multi-emotion Detection**: Shows probability scores for all emotions

### Applications
Perfect for analyzing:
- 💬 **Social media posts** and comments
- 📧 **Customer feedback** and reviews  
- 📝 **Survey responses** and testimonials
- 💭 **Personal journal entries**
- 🎯 **Content moderation** and wellbeing checks
- 📊 **Market research** and sentiment analysis

### Emotions Explained
- **😊 Happy**: Expressions of joy, satisfaction, positive experiences
- **😢 Sad**: Loss, disappointment, melancholy, grief
- **😠 Angry**: Frustration, irritation, outrage, injustice  
- **🤩 Excited**: Anticipation, enthusiasm, high energy
- **😰 Worried**: Anxiety, stress, concern, uncertainty
- **😐 Neutral**: Factual, balanced, emotionally calm statements

*Note: This model detects emotional expression in text, not the writer's actual emotional state.*
"""

# Create the main interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=4, 
        placeholder="Share what's on your mind...\n\nFor example:\n'I'm so excited about my vacation next week!'\n'I'm worried about the presentation tomorrow.'\n'That movie made me really sad.'",
        label="💭 Text to Analyze",
        info="The model works best with natural, personal expressions of feeling."
    ),
    outputs=gr.Label(
        num_top_classes=6, 
        label="🎭 Emotion Detection Results"
    ),
    examples=EXAMPLES,
    title=TITLE,
    description=DESCRIPTION,
    article=ARTICLE,
    theme=gr.themes.Soft(),
    analytics_enabled=False,
)

# Create detailed analysis interface
detailed_demo = gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Enter text for detailed emotion analysis...",
        label="💭 Text to Analyze"
    ),
    outputs=gr.Markdown(label="📊 Detailed Emotion Analysis"),
    examples=EXAMPLES,
    title="📊 Detailed Emotion Analysis",
    description="Get a comprehensive breakdown of emotional content with confidence levels and interpretation.",
    theme=gr.themes.Soft(),
)

# Combine both interfaces in a tabbed layout
tabbed_interface = gr.TabbedInterface(
    [demo, detailed_demo],
    ["🎭 Quick Detection", "📊 Detailed Analysis"],
    title="🤖 AI Emotion Detector - Complete Suite"
)

if __name__ == "__main__":
    print("Starting Emotion Detection app...")
    print("Access the app at: http://localhost:7860")
    tabbed_interface.launch(
        show_error=True,
        height=600
    )