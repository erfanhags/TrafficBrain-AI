import cv2


def show_results(results):

    for name, image in results.items():

        cv2.namedWindow(
            name,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(name, 900, 600)

        cv2.imshow(name, image)

    print("Press Q to close all windows.")

    while True:

        key = cv2.waitKey(100) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyAllWindows()