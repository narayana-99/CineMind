"""
Prints official MovieLens 25M download instructions and resource requirements.
Does NOT automatically download datasets without user consent.
"""

MOVIELENS_25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MOVIELENS_25M_MD5 = "6b51fb2759a8657d3bffbfc42b592a"

if __name__ == "__main__":
    print("CineMind — MovieLens 25M Manual Download Instructions")
    print("=" * 60)
    print(f"Official Source URL : {MOVIELENS_25M_URL}")
    print("Approximate Archive : ~250 MB (.zip)")
    print("Extracted Disk Space: ~1.2 GB+ (plus ~500 MB for interim/processed outputs)")
    print("Expected Target Dir : ml/data/raw/ml-25m/")
    print("")
    print("PowerShell commands to download & extract when ready:")
    print(
        '  Invoke-WebRequest -Uri "https://files.grouplens.org/datasets/movielens/ml-25m.zip" -OutFile "ml/data/raw/ml-25m.zip"'
    )
    print(
        '  Expand-Archive -Path "ml/data/raw/ml-25m.zip" -DestinationPath "ml/data/raw/"'
    )
