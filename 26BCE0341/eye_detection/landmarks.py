"""Landmark indices into MediaPipe Face Landmarker's 478-point face mesh.

0-467 are face-mesh points, 468-477 are the two iris rings (centre + 4 points).
"Left"/"right" are the subject's own eyes.
"""

# Eye Aspect Ratio points, ordered p1..p6 as in Soukupova & Cech (2016):
# p1/p4 = eye corners, p2/p3 = upper lid, p6/p5 = lower lid.
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)

# Corners as (outer, inner) and eyelid mid-points (upper, lower).
RIGHT_EYE_CORNERS = (33, 133)
LEFT_EYE_CORNERS = (263, 362)
RIGHT_EYE_LIDS = (159, 145)
LEFT_EYE_LIDS = (386, 374)

# Closed outline of each eye, used for the eye bounding box and drawing.
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133,
                     173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263,
                    466, 388, 387, 386, 385, 384, 398)

# Iris rings: first index is the centre, the rest lie on the iris edge.
# Which ring belongs to which eye is resolved geometrically in pipeline.py,
# so a swapped ordering in a future model version can't silently break us.
IRIS_RINGS = ((468, 469, 470, 471, 472), (473, 474, 475, 476, 477))

NUM_LANDMARKS_WITH_IRIS = 478
