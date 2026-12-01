"""Known distribution-name to top-level import-name aliases.

This curated table is intentionally incomplete. It provides deterministic
help for common packages whose PyPI distribution name differs from its import
name; metadata names are normalized before lookup.
"""

DISTRIBUTION_TO_IMPORT_NAMES: dict[str, tuple[str, ...]] = {
    "beautifulsoup4": ("bs4",),
    "google-api-python-client": ("googleapiclient",),
    "opencv-contrib-python": ("cv2",),
    "opencv-python": ("cv2",),
    "pillow": ("PIL",),
    "psycopg2-binary": ("psycopg2",),
    "python-dateutil": ("dateutil",),
    "python-dotenv": ("dotenv",),
    "pyyaml": ("yaml",),
    "scikit-learn": ("sklearn",),
}
