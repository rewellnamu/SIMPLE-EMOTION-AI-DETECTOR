# train_model.py
"""
Train an emotion classifier (Happy/Sad/Angry/Excited/Worried/Neutral) and save it to models/emotion.joblib.
Updated to detect emotional states instead of simple positive/negative sentiment.
"""
from __future__ import annotations

import os
from typing import List, Tuple
from joblib import dump 
from sklearn.pipeline import Pipeline 
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import classification_report, accuracy_score 

# --- Realistic emotion dataset ---
SAMPLES: List[Tuple[str, str]] = [
    # --- HAPPY ---
    ("I just got promoted at work! This is the best day ever!", "happy"),
    ("My daughter took her first steps today and I couldn't be more proud!", "happy"),
    ("Finally finished my degree after 4 years of hard work. I'm so thrilled!", "happy"),
    ("Just booked my dream vacation to Italy. Can't wait to explore!", "happy"),
    ("My best friend surprised me with tickets to my favorite band. I'm over the moon!", "happy"),
    ("The weather is perfect today and I'm feeling absolutely wonderful.", "happy"),
    ("Got accepted into my top choice university! Dreams do come true!", "happy"),
    ("My team won the championship! We worked so hard for this moment.", "happy"),
    ("Just adopted the cutest puppy from the shelter. My heart is so full.", "happy"),
    ("Celebrating 5 years with the love of my life today. So grateful!", "happy"),
    ("I love spending Sunday mornings with my family, it makes me so content.", "happy"),
    ("Just finished reading an amazing book that left me feeling inspired.", "happy"),
    ("The sunrise this morning was breathtaking. Nature fills me with joy.", "happy"),
    ("My grandmother is finally coming to visit after two years apart!", "happy"),
    ("I feel so blessed to have such supportive friends in my life.", "happy"),
    ("Just got my test results back and everything looks great!", "happy"),
    ("Cooking dinner with my partner always makes me smile.", "happy"),
    ("I'm so excited about the new project I'm starting at work.", "happy"),
    ("Dancing always puts me in such a good mood, I feel alive!", "happy"),
    ("My garden is blooming beautifully this spring. Pure happiness!", "happy"),
    
    # --- SAD ---
    ("I miss my grandfather so much. It's been a year since he passed away.", "sad"),
    ("My dog of 12 years had to be put down today. I feel so empty inside.", "sad"),
    ("Going through a difficult breakup and everything reminds me of them.", "sad"),
    ("Lost my job today after 8 years with the company. I don't know what to do.", "sad"),
    ("My childhood home is being sold and I'll never see it again.", "sad"),
    ("Feeling really lonely lately, like nobody understands what I'm going through.", "sad"),
    ("Failed my final exam despite studying so hard. I'm devastated.", "sad"),
    ("My best friend moved across the country and I won't see them for years.", "sad"),
    ("Watching old family videos makes me realize how much has changed.", "sad"),
    ("The rainy weather matches my mood perfectly today. Everything feels gray.", "sad"),
    ("I can't stop crying thinking about all the time we wasted fighting.", "sad"),
    ("My favorite restaurant closed down permanently. So many memories there.", "sad"),
    ("Looking at old photos from happier times just makes me feel worse.", "sad"),
    ("I feel like I'm disappointing everyone around me lately.", "sad"),
    ("The holidays are so hard without mom here. The house feels so quiet.", "sad"),
    ("I'm struggling to find meaning in anything right now.", "sad"),
    ("My heart breaks seeing all the suffering in the world.", "sad"),
    ("I wish I could go back and change so many things I said.", "sad"),
    ("Feeling overwhelmed by grief and don't know how to move forward.", "sad"),
    ("I miss the way things used to be when life felt simpler.", "sad"),
    
    # --- ANGRY ---
    ("I can't believe they gave my promotion to someone with less experience!", "angry"),
    ("The customer service at this place is absolutely terrible and rude!", "angry"),
    ("My neighbor keeps playing loud music at 2 AM despite multiple complaints.", "angry"),
    ("Politicians keep making promises they have no intention of keeping!", "angry"),
    ("I'm so sick of people cutting in line like they're more important than everyone else.", "angry"),
    ("My landlord raised the rent again with no improvements to the property!", "angry"),
    ("The referee made such obviously bad calls that cost us the game!", "angry"),
    ("I'm furious that they cancelled my flight with only 30 minutes notice.", "angry"),
    ("People who don't clean up after their dogs make me absolutely livid!", "angry"),
    ("I hate when drivers don't use turn signals and nearly cause accidents!", "angry"),
    ("My coworker takes credit for my ideas in every single meeting!", "angry"),
    ("The insurance company is refusing to cover something that's clearly included!", "angry"),
    ("I'm outraged by how they're treating the environment like it doesn't matter!", "angry"),
    ("My phone company charged me for services I never signed up for!", "angry"),
    ("People who are constantly late show no respect for other people's time!", "angry"),
    ("I'm fed up with having to repeat myself because nobody listens!", "angry"),
    ("The way they handled that situation was completely unprofessional and infuriating!", "angry"),
    ("I'm so mad that they changed the policy without telling anyone!", "angry"),
    ("Dealing with this bureaucratic nonsense is driving me up the wall!", "angry"),
    ("I can't stand people who judge others without knowing their story!", "angry"),
    
    # --- EXCITED ---
    ("I can't sleep because tomorrow is my first day at my dream job!", "excited"),
    ("Only two more days until my wedding! I can barely contain myself!", "excited"),
    ("Just bought tickets to see my favorite artist live for the first time!", "excited"),
    ("My book is getting published next month! I still can't believe it!", "excited"),
    ("We're announcing our pregnancy to our families this weekend!", "excited"),
    ("I'm so pumped for the marathon I've been training for all year!", "excited"),
    ("Can't wait to see my college friends at our reunion next week!", "excited"),
    ("I'm thrilled about starting my master's program in the fall!", "excited"),
    ("Going skydiving for my birthday next month - so nervous but excited!", "excited"),
    ("My startup just got approved for funding! This is really happening!", "excited"),
    ("I'm buzzing with energy about the concert tonight!", "excited"),
    ("Just got the keys to my first house! Moving in this weekend!", "excited"),
    ("My sister is coming home from studying abroad after two years!", "excited"),
    ("I can't wait to show everyone the surprise I've been planning for months!", "excited"),
    ("The job interview went amazing and I should hear back soon!", "excited"),
    ("I'm so stoked about the new video game coming out tomorrow!", "excited"),
    ("Just signed up for cooking classes - always wanted to learn!", "excited"),
    ("My art piece was selected for the gallery exhibition!", "excited"),
    ("I'm vibrating with anticipation for the season finale tonight!", "excited"),
    ("Starting my road trip across the country tomorrow morning!", "excited"),
    
    # --- WORRIED ---
    ("I'm really anxious about the medical test results I'm waiting for.", "worried"),
    ("My teenage daughter hasn't come home yet and won't answer her phone.", "worried"),
    ("I'm stressed about whether I'll have enough money to pay rent this month.", "worried"),
    ("The strange noise my car is making has me concerned about a big repair bill.", "worried"),
    ("I'm nervous about giving my presentation to the board tomorrow.", "worried"),
    ("My dad's been having chest pains and refuses to see a doctor.", "worried"),
    ("I keep thinking about all the things that could go wrong on this trip.", "worried"),
    ("I'm concerned that I'm not doing enough to help my struggling student.", "worried"),
    ("The job market is so competitive, I'm worried I'll never find work.", "worried"),
    ("My relationship has been rocky lately and I'm scared we might break up.", "worried"),
    ("I'm anxious about how my parents will react when I tell them my decision.", "worried"),
    ("The economy is making me nervous about my investments and retirement.", "worried"),
    ("I'm worried that my constant headaches might be something serious.", "worried"),
    ("My boss has been acting strange and I'm concerned about layoffs.", "worried"),
    ("I can't stop thinking about all the ways this plan could fail.", "worried"),
    ("I'm stressed about balancing work and taking care of my elderly mother.", "worried"),
    ("The weather forecast has me worried about our outdoor wedding.", "worried"),
    ("I'm anxious about whether my kids are safe walking home from school.", "worried"),
    ("My friend seems depressed lately and I don't know how to help.", "worried"),
    ("I keep having nightmares about failing my upcoming exam.", "worried"),
    
    # --- NEUTRAL ---
    ("The meeting is scheduled for 3 PM in conference room B.", "neutral"),
    ("I need to pick up groceries on my way home from work today.", "neutral"),
    ("The weather forecast shows rain for the next three days.", "neutral"),
    ("My commute takes about 45 minutes during rush hour.", "neutral"),
    ("The library closes at 8 PM on weekdays and 6 PM on weekends.", "neutral"),
    ("I usually drink coffee in the morning and tea in the afternoon.", "neutral"),
    ("The project deadline has been moved to next Friday.", "neutral"),
    ("There are several restaurants within walking distance of the hotel.", "neutral"),
    ("My dentist appointment is scheduled for next Tuesday at 2 PM.", "neutral"),
    ("The software update will be installed during tonight's maintenance window.", "neutral"),
    ("I typically go to bed around 11 PM and wake up at 7 AM.", "neutral"),
    ("The conference room can accommodate up to 20 people.", "neutral"),
    ("Gas prices have increased by 10 cents since last week.", "neutral"),
    ("The package should arrive within 3-5 business days.", "neutral"),
    ("I need to renew my driver's license before it expires next month.", "neutral"),
    ("The train runs every 15 minutes during peak hours.", "neutral"),
    ("My laptop battery lasts approximately 6 hours on a full charge.", "neutral"),
    ("The store is open from 9 AM to 9 PM Monday through Saturday.", "neutral"),
    ("I have a routine checkup with my doctor scheduled for next week.", "neutral"),
    ("The temperature is expected to reach 75 degrees this afternoon.", "neutral"),
]

def main() -> None:
    print(f"Training emotion classifier with {len(SAMPLES)} samples...")
    
    # Check dataset balance
    emotions = set(label for _, label in SAMPLES)
    print("\nEmotion distribution:")
    for emotion in sorted(emotions):
        count = sum(1 for _, label in SAMPLES if label == emotion)
        print(f"  {emotion.capitalize()}: {count} samples")
    
    X = [t for t, _ in SAMPLES]
    y = [l for _, l in SAMPLES]

    # --- 2) Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # --- 3) Build ML pipeline optimized for multi-class emotion classification ---
    pipe = Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            ngram_range=(1,3),      # Include trigrams for better emotion capture
            min_df=1,               # Minimum document frequency
            max_df=0.95,            # Maximum document frequency
            strip_accents='unicode',
            lowercase=True,
            stop_words='english',
            max_features=5000       # Limit features for better performance
        )),
        ("clf", LogisticRegression(
            max_iter=1000,          # More iterations for multi-class
            C=0.1,                  # Regularization for generalization
            random_state=42,
            multi_class='ovr'       # One-vs-rest for multi-class
        ))
    ])

    # --- 4) Train ---
    print("\nTraining emotion classifier...")
    pipe.fit(X_train, y_train)

    # --- 5) Evaluate ---
    print("\nEvaluating model...")
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # --- 6) Test with sample predictions ---
    print("\n--- Testing with sample predictions ---")
    test_samples = [
        "I'm so excited about my vacation next week!",
        "I miss my family so much, feeling really down today.",
        "This traffic is making me absolutely furious!",
        "I'm worried about the test results from the doctor.",
        "The meeting is at 3 PM tomorrow.",
        "I can't stop smiling, today has been perfect!"
    ]
    
    for sample in test_samples:
        prediction = pipe.predict([sample])[0]
        probabilities = pipe.predict_proba([sample])[0]
        confidence = max(probabilities)
        print(f"Text: '{sample}'")
        print(f"Emotion: {prediction} (confidence: {confidence:.3f})")
        print()

    # --- 7) Save model ---
    out_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "emotion.joblib")
    dump(pipe, model_path)
    print(f"Emotion model saved to: {model_path}")
    
    # Show feature importance for emotions
    print("\n--- Top Features by Emotion ---")
    feature_names = pipe.named_steps['tfidf'].get_feature_names_out()
    
    # Get class names and coefficients
    classes = pipe.named_steps['clf'].classes_
    coefficients = pipe.named_steps['clf'].coef_
    
    for i, emotion in enumerate(classes):
        print(f"\n{emotion.upper()} - Top features:")
        # Get top 5 features for this emotion
        top_indices = coefficients[i].argsort()[-5:][::-1]
        for idx in top_indices:
            print(f"  {feature_names[idx]}: {coefficients[i][idx]:.3f}")

if __name__ == "__main__":
    main()