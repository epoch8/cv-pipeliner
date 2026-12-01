# 0.23.2
- RF-DETR runtime: resolve DataPipe `bridge_model.json` passports to the real `.pth`, and load fine-tuned checkpoints with `trust_checkpoint=True` (torch 2.6 / rfdetr 1.12 `weights_only` safe-load).
- RF-DETR label mapping uses 0-based `class_id` (fine-tune / `prediction_labels`); dropped the incorrect 1-based inference fallback.
- RF-DETR uses rfdetr 1.12 `model.inference()` → `predictor.predict()` by default (`optimize_for_inference=True`), with fallback to `model.predict()` when preparation fails; dropped the removed `optimize_for_inference()` call that silently no-oped and left the latency warning.
- Keep float keypoints/masks coordinates on round-trip; `load_runtime` stays stateless so callers own caching.
- YOLOv5 hub load: always force `torch.load(..., weights_only=False)` for trusted checkpoints. Warm-cache `safe_globals` still missed `numpy.core.multiarray._reconstruct` and broke historical `.pt` files under PyTorch 2.6+.
- `DataConverter` bbox filtering uses `ImageData.model_copy` instead of re-constructing models by hand.

# 0.23.0
- Raised supported Python range to `>=3.11,<3.15`. CI tests 3.11–3.14. The `tensorflow` extra is skipped on Python 3.14 (no wheels yet).
- Added RF-DETR detection/segmentation inferencer: `RFDETR_ModelSpec` / `RFDETRRuntime` under `cv_pipeliner.inferencers.detection.rfdetr` (lazy export `RFDETR_ModelSpec`). Segmentation fills `DetectionResult.masks` polygons; detection leaves masks empty. Optional extra: `cv_pipeliner[rfdetr]`.
- RF-DETR inference works without `rfdetr[plus]`: avoid getattr on plus-only exports, pass `num_classes` / `resolution` when loading weights, and map COCO-style 1-based class ids.
- Extended `COCODataConverter` for RF-DETR / Roboflow export (1-based category ids, `class_names`).
- `torch` extra now includes `PyYAML` so YOLOv5 `torch.hub` load does not fail with `ModuleNotFoundError: No module named 'yaml'`.

# 0.22.4
- Fix YOLOv5 postprocess with `class_names`: `classification_scores_top_n` per bbox is now `[score] * top_n` (was nested one level too deep since 0.16.9), so `BboxData.classification_score` is a float again instead of failing pydantic v2 validation with a 1-element array. Affected only YOLOv5 models with `class_names` set, on images with at least one detected bbox.

# 0.22.3
- `FiftyOneSession` passes `keypoints_scores` as FiftyOne `Keypoint.confidence` (per-point list; round-trip on sample restore).
- Added `keypoints_labels` (`Optional[List[str]]`) to `BaseImageData` (`ImageData` / `BboxData`); kept aligned by `filter_keypoints` / crops / concat.
- Label Studio import/export uses `keypoints_labels` (no longer stored in `additional_info`).
- `visualize_image_data` can draw labels via `include_keypoints_labels=True`.
- Keypoint colors respect `label_to_color` (by `keypoints_labels`, else parent bbox/image color).
- Keypoint captions use bbox-style readability: colored background + black text, nearby free slots around the point (not far stacks), always-on L/Z leader polylines in the keypoint color (routes prefer not crossing other caption/bbox text, including detours around blockers like the bbox label). Shared ``occupied_rects`` stays text-only so keypoint circles do not poison leader routing.
- Added `keypoints_fontsize` for keypoint caption size (`None` → `max(8, fontsize // 2)`, same as before).
- `YOLOv8_ModelSpec` / `KeypointsRegressorModelSpec` accept optional `keypoints_class_names`; when set, inference fills `keypoints_labels` (when `None`, `keypoints_labels` stays `None`).

# 0.22.2
- Added `get_df_keypoints_metrics` (YOLO-style pose OKS metrics: `pose_P`, `pose_R`, `pose_mAP50`, `pose_mAP50_95`) via ultralytics primitives; requires `cv_pipeliner[torch]`.

# 0.22.1
- Added `keypoints_visibility` (`KeypointVisibility` COCO IntEnum) and `keypoints_scores` fields to `BaseImageData` (`ImageData` / `BboxData`).
- YOLOv8 pose inference now populates `BboxData.keypoints_scores` from ultralytics `keypoints.conf`.
- Keypoint filters/crops keep visibility and scores aligned via `BaseImageData.filter_keypoints`.
- Detection runtimes now return `DetectionResult` (not positional tuples); raw backend batches use `RawDetectionPredictions` / `RawDetectionImage`.
- `visualize_image_data` respects COCO `keypoints_visibility` by default (`include_keypoints_visibility=True`; skip unlabeled, outline occluded, fill visible). Set `False` to draw all keypoints as-is. Can draw `keypoints_scores` via `include_keypoint_scores=True`.
- Raised supported Python range to `>=3.9,<3.14` (including `torch` / `tensorflow` extras). CI now uses `uv` and tests 3.9–3.13 with torch/tensorflow/notebooks extras; uninstalls `triton` on runners to avoid CPU import segfaults.
- YOLOv5 hub load uses `trust_repo=True` so CI/non-interactive runs do not hang on the torch.hub trust prompt.
- YOLOv5 hub load works on cold torch.hub cache under PyTorch 2.6+ (`weights_only` default) by temporarily allowing full checkpoint unpickle for the trusted Ultralytics path.
- `torch` extra now includes YOLOv5 hub helpers: `setuptools>=65,<82` (`pkg_resources`), `ipython`, `seaborn`, and `gitpython`.

# 0.22.0
- **Breaking change**: the old `cv_pipeliner.inference_models` package is removed. Model specs and runtimes now live next to their task inferencers under `cv_pipeliner.inferencers.*`.
- Added a shared inference architecture with `ModelSpec`, `Runtime`, `Inferencer`, task-specific core modules, backend helpers, batch utilities, typed result containers, and shared detection postprocessing.
- Migrated data models to pydantic v2 and updated JSON serialization for `ImageData` and `BboxData`.
- Improved `ImageData` / `BboxData` source-field propagation: `image_path`, `image`, `meta_width`, and `meta_height` are propagated to nested bboxes, including reassignment cases.
- Added `COCODataConverter` and exported it from `cv_pipeliner.data_converters` and package-level imports.
- Added optional dependency extras for TensorFlow and Torch/Ultralytics backends.
- Added extensive unit, architecture, import-compatibility, real-model smoke, visualizer, converter, and notebook execution tests.
- Updated CI to run on Python 3.9-3.12 and install all extras for the test suite.
- Reworked documentation: expanded `README.md`, translated and updated `docs/getting_started.ipynb`, and added tested examples for `ImageData` transformations, inference, metrics, FiftyOne, and Label Studio integrations.
- Removed deprecated modules and docs: legacy TensorFlow detection and Detectron2 inference code, `cv_pipeliner.utils.datapipe`, `utils.dataframes`, `utils.download`, `utils.jupyter_visualizer`, `docs/YOLOv8Example.ipynb`, and `docs/yolov8.py.md`.
- Fix `convert_annotation_to_image_data`: keypoints and masks linked to bboxes via Label Studio `relation` annotations are now attached to the corresponding `BboxData` objects (previously they were parsed but dropped, leaving `BboxData.keypoints` empty).
- Fix Label Studio keypoint export: per-keypoint labels are taken from `BboxData.additional_info['keypoints_labels']` (populated on import from `value.keypointlabels`), with fallback to the `keypoints_labels` argument; exported keypoints also include `parentID` per Label Studio docs.

# 0.21.2
- Fix loading classification models in `.keras` format.
- Fix CUDA OOM error in segmentation YOLOv8.

# 0.21.1
- Added `image_data_matching_class` in `get_df_pipeline_metrics` and `get_df_detection_metrics` for using custom `ImageDataMatching` class.

# 0.21.0
- Git LFS files are now excluded from the repo.

# 0.20.2
- `split_image_data_by_grid` is fully refactored and now accepts `allow_large_coords`, `split_by_grid_minimum_size`, `minimum_crop_intersection_area` and `minimum_relative_size_of_inner_bboxes` arguments to control which bboxes are included in crops when an image is split by grid.
- Fix `visualize_image_data` when `BboxData` doesn't have a source image, but `ImageData` does.

# 0.20.1
- Added new argument `ignore_classes` in `image_data.utils.non_max_suppression_image_data_using_tf`

# 0.20.0
- Python 3.12 support added.
- Added new function in `image_data.utils`: `combine_mask_polygons_to_one_polygon`; it is used when a mask needs to be represented as one large polygon (by using thin polygons between large polygons).
- Added segmentation YOLOv8 support.
- Label Studio conversion to `ImageData` and back now supports masks.
- `get_df_detection_metrics` and `get_df_pipeline_metrics` now have `images_support` column!
- `get_df_detection_recall_per_class` is removed; use `get_df_pipeline_metrics` instead.

# 0.19.1
- Fixes with `FiftyOne` usage in datapipe.

# 0.19.0
- Added new field in `ImageData` and `BboxData`: `mask`, used for segmentation tasks. It can be an image path, an `np.ndarray` image, or a list of polygon points. See `docs/getting_started` for new examples.
- Argument `use_labels` in `visualize_image_data` is deprecated. Use `include_labels` instead.
- `visualize_images_data_side_by_side` is deprecated and removed from `cv_pipeliner`. Use `concat_images` for two images_data instead.
- `visualize_image_data`: added new arguments `include_mask`, `mask_alpha`, `label_to_color`, `default_color`, `xmin_offset`, `ymin_offset`, `xmax_offset`, `ymax_offset`:
  * `include_mask` -- draws colorful masks on image if they exist
  * `mask_alpha: float = 0.5` -- alpha to combine masks with the original image
  * `label_to_color: Dict[str, str]` -- color mapping for labels, if provided
  * `default_color: str = 'lime'` -- default color if the label is unknown
  * `xmin_offset`, `ymin_offset`, `xmax_offset`, `ymax_offset` -- draw bboxes with offsets; can be integers (in pixels) or floats (relative to bbox sizes)
- Added mask support for `crop_image_data`, `rotate_image_data`, `resize_image_data` and `apply_perspective_transform_to_image_data`.
- All `visualizers` are deprecated and removed from lib.

# 0.18.1
- Added `custom_objects` in model_spec `tf.keras` TensorFlow models.
- Added `skip_validation` in model_spec Yolov5.
- Fix some pydantic bugs.

# 0.18.0
- `COCODataConverter` had the wrong name; it is fixed to `YOLODataConverter` and `YOLOLabelsFile`. Sorry, everyone, it is better to make corresponding migrations in your projects (for datapipe users: just rename tables).
- Added new argument `exif_transpose=False` to `ImageData.open_image()`. When `True`, the image is rotated according to the EXIF tag.

# 0.17.5
- Add `allow_reuse=True` to validators for some cases with ImageData

# 0.17.4
- Fix pipeline's error when bboxes predictions are empty


# 0.17.3
- Attempts to fix IPython requirements.
- Fixed `image_data.open_image(inplace=True)` error.

# 0.17.2
- Removed deprecated `reporters` folder
- Removed `ipython` from requirements
- Added accounting for EXIF tags when converting annotations to Label Studio.

# 0.17.1
- Updated `pathy`'s requirements.

# 0.17.0
- Project is now buildable by poetry. `requirements.txt` and `setup.py` are removed.
- Added `YOLOv8_ModelSpec`
- Added pydantic 2+ version support.

# 0.16.8
- Fix `get_image_size` when filepath is bytes type

# 0.16.7
- Fix yolov5's loading model.

# 0.16.5-0.16.6
- (new) Added parallel open images in BatchGenerator for `ImageData` (default: 64 workers)
- Removed noisy verbose logs when running inference with TensorFlow classification models.
- Code is reformatted.

# 0.16.4
- `ImageDataTableStoreDB` default value `create_table` changed from `True` to `False`
- Fix memory problems when using big images and additional_bboxes_data in images_data.

# 0.16.1-0.16.3
- Bug fixes.

# 0.16.0
- `ImageData` and `BboxData` are intensively refactored: they are now pydantic's BaseModel with improved conversion to JSON.
- **BREAK CHANGES**: `ImageData.json()` and `BboxData.json()` now returns `str` (formerly: `Dict[str, Any]`).
- Update requirements.txt to newer versions.

# 0.15.4
- Dirty hack to make it work when FiftyOne cannot start in `FifyOneSession` the first time (by @elephantum)
- When counting metrics with empty elements, np.average now returns np.nan

# 0.15.3
- Fix input_size typing for pydantic in TensorFlow_ClassificationModelSpec and TensorFlow_ClassificationModelSpec_TFServing

# 0.15.2
- Object Detection models now have device= arguments (for CPU inference)
- Semaphores removed in `FiftyOneImagesDataTableStore` (for building Prefect images)

# 0.15.1
- Bugfixes

# 0.15.0
- All inference_models changed from `@dataclass` to `pydantic.BaseModel`
- All inference_models have new field `id` used for storing models in memory. Useful for datapipe-like inference.

# 0.14.0
- Added new fields for `ImageData`:     `classification_score`, `top_n`, `labels_top_n`, `classification_scores_top_n` (similar to those fields in `BboxData`). They are used when `ImageData` is being submitted in `ClassificationInferencer` (thanks to @pixml27)
- Fix bug when `progress_callback` in `ClassificationInferencer` didn't update progress when tqdm is turned off.

# 0.13.1
- Added ModelSpec `MMPose_KeypointsRegressorModel` (thanks to @zakutnyaya)

# 0.13.0
- Added `meta_width` and `meta_height` for `ImageData` and `BboxData` to cache information about source image height and width in calculations. They are also written and parsed in json() when image_data are opened once or when `force_include_meta=True` (new argument).
- Transformations with image_data `rotate_image_data`, `resize_image_data`, `thumbnail_image_data`, `crop_image_data`, `apply_perspective_transform_to_image_data` and `split_image_by_grid` now work with image_data without source images like `image_data.image_path` and `image_data.image`, but only when `meta_width` and `meta_height` are available. This can be used for recalculating changed annotations when the image itself does not change.
- `cv_pipeliner.utils.images_data.split_image_data_by_grid` is fixed and now saves additional bboxes_data; added required argument `remove_bad_coords: bool` for deleting bboxes that are not inside crops.
- In `cv_pipeliner.utils.datapipe` added new table stores: `ImageDataTableStoreDB` for storing `ImageData` inside any database (SQLite or Postgres) and `ConnectedImageDataTableStore` for combining images from `TableStoreFiledir` and their corresponding `ImageData` with image_paths.
- Added property `keypoints_n` for `ImageData` and `BboxData`.
- Added `convert_image_data_to_annotation` and `convert_annotation_to_image_data` in `cv_pipeliner.utils.label_studio` for annotations with one `RectangleLabels` and additional `KeyPointLabels` which takes into account the relationship between boxes and their corresponding keypoints.
- Updated `FifyOneSession` in `cv_pipeliner.utils.fiftyone`, now it supports cloud running.
- Added `FiftyOneImagesDataTableStore` in `cv_pipeliner.utils.datapipe` that converts `ImageData` to a FiftyOne database and vice versa.
- `get_image_size()` in `cv_pipeliner.utils.imagesize` now takes EXIF tags into account.
- DataConverter's `get_images_data_from_annots` now runs in parallel as possible.
- Added new functions `cv_pipeliner.utils.images.tf_resize_with_pad` and `rescale_bboxes_with_pad`.
- Added new field `use_default_preprocess_and_postprocess_input` in `YOLOv5_TFLite_ModelSpec` for using standard YOLOv5 preprocessing and postprocessing functions from the previous paragraph.

# 0.12.0
- Fix `bbox_data.json()` when values are written as np.int64
- Add `utils.datapipe.COCOLabelsFile` for datapipe
- Add argument `score_threshold` in `utils.images_datas.non_max_suppression_image_data_using_tf`
- Fixes in `parse_rectangle_labels_to_bbox_data` and `convert_image_data_to_rectangle_labels` in `utils.label_studio`
- Add new argument `thumbnail_size` in `cv_pipeliner.visualize_image_data`
- `ImageData.from_json` and `BboxData.from_json` now have arguments `image_data_cls` and `bbox_data_cls` for parsing JSON of child's classes.
- Add `threshold_score` in `utils.images_data.non_max_suppression_image_data_using_tf`
- `thumbnail_image` and `thumbnail_image_data` also accept `int`, meaning size of `(int, int)`.
- `YOLOv5_TFLite_ModelSpec` is now more stable
- Added `bbox_data.area` for calculating bbox's area
- The function `cv_pipeliner.utils.images_data.non_max_suppression_image_data` is refactored and works faster


# 0.11.1
- Add argument `warp_flags` in `cv_pipeliner.utils.images_data.rotate_image_data`
- Add clipping when `cv_pipeliner.utils.images.denormalize_bboxes`

# 0.11.0
- Added new inference models: `KeypointsRegressorModel`, `YOLOv5_DetectionModel` and `TensorFlow_EmbedderModel`
- Name of detectron2's models `Pytorch_DetectionModel` changed to `Detectron2_DetectionModel`
- `thumbnail_image_data` now works when image size needs to be increased while preserving aspect ratio.
- `rotate_image_data` has 2 more arguments: `border_mode` and `border_value`
- Fix bug when `ImageData.from_json` doesn't give keypoints
- (FIXME) Added module `cv_pipeliner.utils.export` to export main models (Object Detection API, YOLOv5) to fixed `saved_model` and `.tflite` for mobile developments.
- Added better `__repr__` for `ImageData` and `BboxData` (removed `image` and `cropped_image` from them)


# 0.10.0
- `BboxData` now accepts floats xmin, ymin, xmax, ymax
- `ImageData.from_json()` can now be used on paths to json files
- Added `COCODataConverter` for COCO annotations
- Added tests for `DataConverter`
- Added `utils.imagesize` (taken from https://github.com/shibukawa/imagesize_py), with support of fsspec file-like objects
- Added DetectionModel for YOLOv5 in `inference_models.detection.yolov5`
- Pipeline's model logging level changed from INFO to DEBUG.
- Add `FiftyOneSession` for simpler use with FiftyOne (in `utils.fiftyone`)
- Added function `utils.images_data.flatten_additional_bboxes_data_in_image_data`
- `DetectionInferencer`, `ClassificationInferencer` and `PipelineInferencer` now can accept list of `ImageData` (of `BboxData` for `ClassificationInferencer`), with `batch_size_default=16` for Detection/Pipeline and `batch_size_default=32` for Classification
- Add method `.load_detection_inferencer()` to class `DetectionModelSpec` that loads model and returns corresponding `cv_pipeliner.inferencers.DetectionInferencer`
- Add method `.load_classification_inferencer()` to class `ClassificationModelSpec` that loads model and returns corresponding `cv_pipeliner.inferencers.ClassificationInferencer`
- Add method `.load_pipeline_inferencer()` to class `PipelineModelSpec` that loads model and returns corresponding `cv_pipeliner.inferencers.PipelineInferencer`
- Argument `classification_model_spec` is now `None` by default for `PipelineModelSpec`
- Add argument `return_as_pil_image: bool` set default as `False` in `visualize_image_data`, `visualize_images_data_side_by_side` and `visualize_image_data_matching_side_by_side`, that returns images as `PIL.Image.Image`


# 0.9.0
- Added `preprocess_input` and `input_size` for Object Detection API detectors;
- Fix exception bug in `non_max_suppression_image_data_using_tf` when `image_data.bboxes_data` are empty
- Added argument `additional_bboxes_data_depth` to `visualize_image_data` to display only first `depth` additional_bboxes_data
- Add variable `__version__` to package 

# 0.8.2
- Change function `cv_pipeliner.utils.images_datas.non_max_suppression_image_data_iou` -> `cv_pipeliner.utils.images_datas.non_max_suppression_image_data`
- Fix bugs in `non_max_suppression_image_data` when detection_score is None, additional_info is not updated

# 0.8.0-0.8.1

- Fix bugs

# 0.7.8

- Add changes in KFServing inferences.

# 0.7.6

- Add callbacks arguments in Inferencers for progress bars

# 0.7.5

- Add parallel inference for object detection (need joblib)
- Classification Inferencer now accepts ImageData generators

# 0.7.0+

- Apps moved to `epoch8/cv-demostand`
- TensorFlow is not required
- Reporter for detection/pipeline works faster

# 0.6.2 (2021-04-14)

- Improved algorithm for matching true and predicted images data (ImageDataMatching) 

# 0.6.0-0.6.1 (2021-04-01)

- Add Mean Expected Steps metrics
- Major apps code refactor (migrate from Streamlit to Dash)

# 0.5.1 (2021-03-12)

- Add precision@K classification metrics
- Fix `cv_pipeliner.complex_pipelines` module bug

# 0.5.0 (2021-03-11)

- Detector now can be pipeline itself
- Add complex pipeline: TextDetection

# 0.4.5 (2021-01-18)

- Package `object_detection` is now not required

# 0.4.4 (2021-01-18)

- Annotation in dataset browser is made better: top-n is now showed in annotation list.
- Backups in annotation mode are now made every hour.

# 0.4.3 (2021-01-13)

- Added quick annotation mode in the main app for model quality research
