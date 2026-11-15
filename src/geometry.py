import cv2
import numpy as np


def signed_line_side(point, line):

    x, y = point

    x1, y1, x2, y2 = line

    return (

        (x2 - x1) * (y - y1)

        -

        (y2 - y1) * (x - x1)

    )


def point_in_polygon(point, polygon):

    if not polygon:
        return False

    contour = np.array(

        polygon,

        dtype=np.int32

    )

    return cv2.pointPolygonTest(

        contour,

        point,

        False

    ) >= 0


def draw_counting_line(frame, line):

    x1, y1, x2, y2 = map(int, line)

    cv2.line(

        frame,

        (x1, y1),

        (x2, y2),

        (0, 220, 255),

        2

    )

    cv2.putText(

        frame,

        "COUNT LINE",

        (x1 + 8, max(25, y1 - 10)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 220, 255),

        2

    )