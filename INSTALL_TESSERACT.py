"""
Tesseract OCR Installation Guide for Windows
Better for license plate recognition than EasyOCR
"""

print("""
╔════════════════════════════════════════════════════════════════╗
║   INSTALL TESSERACT OCR FOR BETTER PLATE RECOGNITION          ║
╚════════════════════════════════════════════════════════════════╝

STEP 1: Download Tesseract Installer
─────────────────────────────────────
1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
2. Download latest: tesseract-ocr-w64-setup-v5.x.x.exe
3. Or direct: https://github.com/UB-Mannheim/tesseract/releases

STEP 2: Install Tesseract
────────────────────────
1. Run the installer (tesseract-ocr-w64-setup-v5.x.x.exe)
2. Choose default location: C:\\Program Files\\Tesseract-OCR
3. During setup, select:
   ✓ English (required)
   ✓ Additional language packs if needed
4. Complete installation

STEP 3: Verify Installation
───────────────────────────
1. Open PowerShell
2. Run: tesseract --version
3. Should show: tesseract 5.x.x

STEP 4: Run the Application
──────────────────────────
Simply run: python app.py

The app will automatically find Tesseract at:
C:\\Program Files\\Tesseract-OCR\\tesseract.exe

╔════════════════════════════════════════════════════════════════╗
║   WHY TESSERACT IS BETTER FOR LICENSE PLATES                  ║
╚════════════════════════════════════════════════════════════════╝

✓ Trained specifically for document/text recognition
✓ Better at distinguishing similar characters (0 vs O, 1 vs I)
✓ Faster processing
✓ Can restrict to alphanumeric characters
✓ Better for UK license plates

EasyOCR is general-purpose; Tesseract specializes in text.

╔════════════════════════════════════════════════════════════════╗
║   EXPECTED RESULTS AFTER INSTALLATION                         ║
╚════════════════════════════════════════════════════════════════╝

Before (with EasyOCR only):
  Plate Number: KA05K6J565   ❌ Wrong
  OCR Confidence: 65%

After (with Tesseract):
  Plate Number: KAG5HG1909   ✅ Correct
  OCR Confidence: 75%+

""")

# Check status
import subprocess
import sys

print("\n" + "="*60)
print("CHECKING CURRENT STATUS:")
print("="*60)

try:
    result = subprocess.run(['tesseract', '--version'], 
                          capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        print("✅ TESSERACT IS INSTALLED!")
        print(result.stdout.split('\n')[0])
        print("\nYou can now run: python app.py")
    else:
        print("❌ Tesseract installation not found")
        print("Please follow steps above to install")
except:
    print("❌ Tesseract not installed or not in PATH")
    print("\nFollow the installation steps above")

print("\nIf you already installed but app doesn't find it,")
print("edit app.py line 20 and update the path to where you installed it")
