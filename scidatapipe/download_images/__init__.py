"""Paper PDF / HTML download + figure/table extraction."""
from scidatapipe.download_images.downloader import DownloadResult, download_paper
from scidatapipe.download_images.extractor import main, process_submission

__all__ = ["DownloadResult", "download_paper", "process_submission", "main"]
