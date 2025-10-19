import cv2
import webbrowser
from deepface import DeepFace
from datetime import datetime

# -------- Outfit & Music suggestions --G------
OUTFIT_SUGGESTIONS = {
    "happy": "Try a bright T-shirt with light jeans or a summer shirt!",
    "sad": "A cozy hoodie and comfy track pants would lift your mood.",
    "angry": "Go with loose casuals — maybe dark colors to chill down.",
    "neutral": "A simple polo or sweatshirt — clean and confident.",
    "fear": "Soft pastel tones — calming and peaceful vibe.",
    "disgust": "Fresh whites and blues — refreshing energy!",
    "surprise": "Trendy sneakers and a casual jacket — be spontaneous!"
}

MUSIC_LINKS = {
    "happy": "https://www.youtube.com/results?search_query=happy+songs+playlist",
    "sad": "https://www.youtube.com/results?search_query=sad+songs+playlist",
    "angry": "https://www.youtube.com/results?search_query=workout+music+playlist",
    "neutral": "https://www.youtube.com/results?search_query=chill+playlist",
    "fear": "https://www.youtube.com/results?search_query=calm+music+playlist",
    "disgust": "https://www.youtube.com/results?search_query=positive+vibes+playlist",
    "surprise": "https://www.youtube.com/results?search_query=party+hits+playlist"
}

FONT = cv2.FONT_HERSHEY_SIMPLEX

def analyze_emotion(frame):
    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        return result['dominant_emotion']
    except:
        return None

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not found!")
        return

    last_detected = "neutral"
    last_time = datetime.now()

    print("AI Mirror started! Press 'm' for music, 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Re-detect mood every 1.5 seconds
        if (datetime.now() - last_time).total_seconds() > 1.5:
            mood = analyze_emotion(frame_rgb)
            if mood:
                last_detected = mood.lower()
                last_time = datetime.now()

        outfit = OUTFIT_SUGGESTIONS.get(last_detected, "Simple and stylish outfit works best!")
        cv2.putText(frame, f"Mood: {last_detected}", (10, 40), FONT, 1, (255, 255, 255), 2)
        cv2.putText(frame, outfit, (10, 80), FONT, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'm' for music | 'q' to quit", (10, frame.shape[0] - 20), FONT, 0.5, (200, 200, 200), 1)

        cv2.imshow("AI Mirror - Mood Recommender", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            link = MUSIC_LINKS.get(last_detected, MUSIC_LINKS['neutral'])
            print(f"🎵 Opening music for your {last_detected} mood...")
            webbrowser.open(link)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
