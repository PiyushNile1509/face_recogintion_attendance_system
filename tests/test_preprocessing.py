import pytest
import cv2
import numpy as np
from app.preprocessing.image_processor import ImageProcessor


@pytest.fixture
def processor():
    return ImageProcessor()


@pytest.fixture
def sample_image():
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def face_image():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 128
    cv2.circle(img, (100, 100), 50, (200, 150, 100), -1)
    return img


class TestImageProcessor:
    def test_preprocess_valid_image(self, processor, sample_image):
        result = processor.preprocess(sample_image)
        assert result is not None
        assert len(result.shape) == 3

    def test_preprocess_invalid_image(self, processor):
        with pytest.raises(ValueError):
            processor.preprocess(None)

    def test_preprocess_empty_image(self, processor):
        with pytest.raises(ValueError):
            processor.preprocess(np.array([]))

    def test_clahe_applied(self, processor, sample_image):
        result = processor._apply_clahe(sample_image)
        assert result.shape == sample_image.shape

    def test_histogram_equalization(self, processor, sample_image):
        result = processor._apply_histogram_equalization(sample_image)
        assert result.shape == sample_image.shape

    def test_gaussian_blur(self, processor, sample_image):
        result = processor._apply_gaussian_blur(sample_image)
        assert result.shape == sample_image.shape

    def test_median_blur(self, processor, sample_image):
        result = processor._apply_median_blur(sample_image)
        assert result.shape == sample_image.shape

    def test_brightness_correction(self, processor, sample_image):
        result = processor._apply_brightness_correction(sample_image)
        assert result.shape == sample_image.shape

    def test_contrast_enhancement(self, processor, sample_image):
        result = processor._apply_contrast_enhancement(sample_image)
        assert result.shape == sample_image.shape

    def test_gamma_correction(self, processor, sample_image):
        result = processor._apply_gamma_correction(sample_image, 1.5)
        assert result.shape == sample_image.shape

    def test_resize_large_image(self, processor):
        large = np.random.randint(0, 255, (2000, 2000, 3), dtype=np.uint8)
        result = processor._resize(large)
        assert max(result.shape[0], result.shape[1]) <= processor.target_size

    def test_resize_small_image(self, processor):
        small = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = processor._resize(small)
        assert result.shape == small.shape

    def test_blur_detection(self, processor, sample_image):
        is_blurry, score = processor.detect_blur(sample_image)
        assert isinstance(is_blurry, (bool, np.bool_))
        assert isinstance(score, float)

    def test_brightness_detection(self, processor, face_image):
        status, value = processor.detect_brightness(face_image)
        assert status in ["dark", "normal", "bright"]
        assert isinstance(value, float)

    def test_face_quality_good(self, processor, face_image):
        valid, message = processor.validate_face_quality(face_image)
        assert isinstance(valid, bool)

    def test_face_quality_blurry(self, processor):
        blurry = np.ones((200, 200, 3), dtype=np.uint8) * 128
        valid, message = processor.validate_face_quality(blurry)
        assert isinstance(valid, bool)

    def test_extract_face_region(self, processor, sample_image):
        bbox = (50, 50, 200, 200)
        face = processor.extract_face_region(sample_image, bbox)
        assert face.shape[0] == 150
        assert face.shape[1] == 150

    def test_draw_face_box(self, processor, sample_image):
        bbox = (50, 50, 200, 200)
        result = processor.draw_face_box(sample_image, bbox, "Test", 0.95)
        assert result is not None
        assert result.shape == sample_image.shape
