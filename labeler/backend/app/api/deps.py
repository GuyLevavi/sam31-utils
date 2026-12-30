from app.config import get_settings
from app.services.annotation_store import AnnotationStore
from app.services.dataset import DatasetPlanner
from app.services.export_jobs import ExportJobs
from app.services.modality import ModalityService
from app.services.performance import PerformanceMonitor
from app.services.sam_pool import SAMPool
from app.services.undo import UndoStore
from app.services.video_service import VideoService

settings = get_settings()
video_service = VideoService(settings.projects_dir)
annotation_store = AnnotationStore(settings.projects_dir)
undo_store = UndoStore(annotation_store)
sam_service = SAMPool(settings, annotation_store)

account_store = video_service.account_store

modality_service = ModalityService(settings.projects_dir, annotation_store)
dataset_planner = DatasetPlanner(annotation_store, modality_service)
export_jobs = ExportJobs(settings.projects_dir)
performance = PerformanceMonitor(settings.projects_dir / "performance.csv")
