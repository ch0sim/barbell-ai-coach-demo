from core.exercises.base import ExercisePlugin, get_exercise, list_exercises
from core.exercises import squat as _plugins  # noqa: F401  (레지스트리 등록)

__all__ = ["ExercisePlugin", "get_exercise", "list_exercises"]
