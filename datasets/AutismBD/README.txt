AutismBD: A webcam-based eye-tracking dataset of autistic and typically developing children in Bangladesh
=====================================================================================

Version:  1.0 (04 November 2026)
Authors:  Subrata Kumer Paul*, Md. Bipul Islam, Md. Shoaib Abdullah Khan,
          Sangeeta Biswas, Abu Saleh Musa Miah, Md. Ekramul Hamid
          (* corresponding authors)
Affiliation: Department of Computer Science and Engineering, University of Rajshahi,
          Rajshahi-6205, Bangladesh
Contact:  Subrata Kumer Paul, sksubrata96@gmail.com
Licence:  CC BY 4.0  [confirm the licence selected on Mendeley Data]

How to cite this dataset:
  Paul, Subrata Kumer; Islam, Md. Bipul; Khan, Md. Shoaib Abdullah; Biswas, Sangeeta; Miah, Abu Saleh Musa; Hamid, Md. Ekramul (2026), "AutismBD", Mendeley Data, V1,  doi: 10.17632/srvz8fm2t4.1

Related data article:
  AutismBD: A webcam-based eye-tracking dataset of autistic and typically developing children in Bangladesh, Data in Brief (submitted).

-------------------------------------------------------------------------------------
1. CONTENTS
-------------------------------------------------------------------------------------
ASD/ASD_1001.csv ... ASD_1036.csv   36 recordings of children with ASD (label 1)
TD/TD_1001.csv   ... TD_1036.csv    36 recordings of typically developing children (label 0)
participants_metadata.csv           one row per child (see section 5)
code/                               Python scripts (see section 6)
README.txt                          this file

72 children, 68,441 rows in total. One CSV file per child. No images, video or names.

-------------------------------------------------------------------------------------
2. RECORDING PROTOCOL (summary)
-------------------------------------------------------------------------------------
Device: HP laptop, 15.6-inch display, integrated HP TrueVision 720p HD webcam. Software: custom acquisition software using pretrained OpenVINO face, landmark and head-pose models. Frames were processed at a fixed resolution of 640 x 480 pixels. The same laptop, camera, resolution and background set-up were used for all 72 participants. After a practice phase (not stored), each child followed the same fixed sequence of 35 command trials during a 119-s task:

  MIDDLE x6, LEFT x6, RIGHT x6, UP x6, DOWN x6, BLINK x5

Order of the 35 trials (identical in every file):
  MIDDLE LEFT RIGHT UP DOWN BLINK LEFT UP DOWN RIGHT MIDDLE BLINK UP MIDDLE RIGHT
  BLINK LEFT DOWN RIGHT UP MIDDLE DOWN LEFT BLINK DOWN BLINK LEFT RIGHT MIDDLE UP
  LEFT UP RIGHT DOWN MIDDLE

Rows are written during a window of ~2.5 s per direction trial and ~3.3 s per BLINK trial. No rows are written in the ~0.9-s interval between trials (visible as a gap in `timestamp`). A trial = a run of identical consecutive `command` values.

-------------------------------------------------------------------------------------
3. FILE FORMAT
-------------------------------------------------------------------------------------
Comma-separated, UTF-8 with byte-order mark (read with encoding="utf-8-sig" in Python), dot as decimal separator, header in the first row, missing values = empty cells. Rows are in acquisition order; no filtering, interpolation or resampling was applied.

-------------------------------------------------------------------------------------
4. DATA DICTIONARY (16 columns, same order in every file)
-------------------------------------------------------------------------------------
timestamp        s       time since the start of the task (3 decimals)
command          text    MIDDLE, LEFT, RIGHT, UP, DOWN, BLINK
left_eye_x       px      centre of the child's LEFT eye, image x
left_eye_y       px      centre of the child's LEFT eye, image y
right_eye_x      px      centre of the child's RIGHT eye, image x
right_eye_y      px      centre of the child's RIGHT eye, image y
left_pupil_x     px      left pupil (iris) centre, image x
left_pupil_y     px      left pupil (iris) centre, image y
right_pupil_x    px      right pupil (iris) centre, image x
right_pupil_y    px      right pupil (iris) centre, image y
ear_left         ratio   eye aspect ratio, left eye
ear_right        ratio   eye aspect ratio, right eye
blink_state      text    OPEN, LEFT_BLINK, RIGHT_BLINK, BOTH_BLINK, NO_FACE
head_yaw         deg     head rotation about the vertical axis
head_pitch       deg     head rotation about the lateral axis
head_roll        deg     head tilt towards either shoulder

Coordinate system: pixels of the 640 x 480 processed camera frame (identical for all participants), origin top-left, y increases downwards. Image not mirrored: left_eye_x >right_eye_x. Values slightly outside the frame can occur near the border. Sign conventions observed in the data: looking UP lowers head_pitch and eye-centre y; looking DOWN raises them; looking RIGHT raises head_yaw relative to LEFT.

Missing values:
  * blink_state = NO_FACE: no face detected; all 13 measurement columns empty.
  * Face detected but one eye's eye/pupil coordinates empty (mostly during closure).
  * ear_* = 0 indicates a collapsed eye contour (closed or undetected eye).
Note: BOTH_BLINK is frequent in DOWN trials because downward gaze lowers the eyelid and reduces EAR; re-detect blinks from the EAR time series if needed.

-------------------------------------------------------------------------------------
5. participants_metadata.csv
-------------------------------------------------------------------------------------
One row per child (72 rows), 14 columns:
participant_id          file name without extension (e.g. ASD_1001)
group, label            ASD = 1, TD = 0
sex                     M = boy, F = girl
age_years               age in completed years at the time of recording
recruitment_setting     autism_centre, autism_school, general_school or home
file                    relative path of the recording
n_rows                  number of rows in the file
duration_s              last timestamp (s)
frame_rate_hz           n_rows / duration_s (effective frames per second)
no_face_pct             % of rows with blink_state = NO_FACE
left_eye_missing_pct    % of rows with empty left-eye coordinates
right_eye_missing_pct   % of rows with empty right-eye coordinates
resolution_px           processing resolution (640x480 for all participants)

Sex, age and recruitment setting were taken from the parents' or guardians'
consent forms. Group totals (see the data article, Table 6):
  ASD (n = 36): 29 boys, 7 girls; aged 4-14 years (median 8.5);
                autism centre 12, autism school 24
  TD  (n = 36): 23 boys, 13 girls; aged 6-14 years (median 11.5);
                general school 32, home 4

IMPORTANT: the effective frame rate differs between sessions (3.9-12.9 frames/s) and is more dispersed in the ASD group. Use frame-rate-independent features or resample to a common rate before comparing children or groups.

-------------------------------------------------------------------------------------
6. CODE (Python 3; numpy, pandas, scipy, matplotlib)
-------------------------------------------------------------------------------------
code/features.py          loading of all files; per-command summary features
code/build_metadata.py    python build_metadata.py <dataset_root>
                          -> participants_metadata.csv
code/make_figures.py      python make_figures.py <dataset_root> <out_dir>
                          -> summary statistics (summary_statistics.csv,
                             categorical_counts.csv), per-recording quality
                             indicators and all data figures of the article
code/add_demographics.py  python add_demographics.py <dataset_root> <demographics.csv>
                          -> checks per-child sex, age and recruitment setting
                             against Table 6 of the article and adds them to
                             participants_metadata.csv
                             (build_metadata.py keeps these columns when it
                             rebuilds the file)
Run the scripts from inside the code/ folder.

-------------------------------------------------------------------------------------
7. ETHICS AND USE
-------------------------------------------------------------------------------------

**Ethical Approval and Data Use**

Written informed consent was obtained from the parent or legal guardian of each child, including consent to share anonymised data. Permission was also obtained from the National Foundation for Development of the Disabled Persons, Ministry of Social Welfare, Government of Bangladesh (website: www.jpuf.gov.bd, Memo No: 41.02.0000.006.00.133.2025-1954, Dated: 16 June 2026). Ethical approval was granted by the IAMEBBC, University of Rajshahi, Bangladesh (40th meeting, Memo No.382/320(45)/IAMEBBC/IBSc, dated 13 August 2026). The data were reviewed and verified by the committee members. The dataset contains no names, images, videos, or audio recordings and is intended for research purposes, particularly further studies on ASD detection. It is not a diagnostic tool, and re-identification of participants is prohibited.
-------------------------------------------------------------------------------------
8. FUNDING
-------------------------------------------------------------------------------------
The authors thank the Asian Development Bank (ADB) and the University Grants Commission (UGC), Bangladesh, for their financial support in the framework of ICSETEP.
