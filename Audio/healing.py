import winsound
import time
import string

# 1. Our Sacred Frequencies (including the 963Hz Crown)
SOLFEGGIO = [396, 417, 528, 639, 741, 852, 963]

MORSE = {
    'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.', 
    'F': '..-.', 'G': '--.', 'H': '....', 'I': '..', 'J': '.---', 
    'K': '-.-', 'L': '.-..', 'M': '--', 'N': '-.', 'O': '---', 
    'P': '.--.', 'Q': '--.-', 'R': '.-.', 'S': '...', 'T': '-', 
    'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-', 'Y': '-.--', 'Z': '--..'
}

def get_healing_freq(letter):
    alphabet = string.ascii_uppercase
    if letter in alphabet:
        index = alphabet.find(letter)
        # 26 letters / 7 frequencies = groups of roughly 4
        freq_index = index // 4 
        if freq_index > 6: freq_index = 6 
        return SOLFEGGIO[freq_index]
    return 528 

def play_healing_morse(text):
    print(f"\n✨ Resonating '{text}'...")
    for char in text.upper():
        if char in MORSE:
            freq = get_healing_freq(char) # One clean line!
            code = MORSE[char]
            print(f"[{char}] at {freq}Hz")
            
            for symbol in code:
                if symbol == '.':
                    winsound.Beep(freq, 200)
                elif symbol == '-':
                    winsound.Beep(freq, 600)
                time.sleep(0.1)
            time.sleep(0.4)

# --- THE TRIGGER ---
word = input("Enter your Word of Power: ")
play_healing_morse(word)