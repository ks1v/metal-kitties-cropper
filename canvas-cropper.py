import cv2
import numpy as np
import os
import sys

def order_points(pts):
    """
    Orders coordinates in the order: top-left, top-right, bottom-right, bottom-left.
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def four_point_transform(image, pts, padding=0):
    """
    Applies the perspective transform to obtain a top-down view of the image.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    if padding > 0:
        tl += [-padding, -padding]
        tr += [padding, -padding]
        br += [padding, padding]
        bl += [-padding, padding]

    # Compute the width of the new image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # Compute the height of the new image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # Construct the set of destination points
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # Compute the perspective transform matrix and apply it
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight), borderValue=(255, 255, 255))

    return warped

def process_image(image_path, debug=False):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return

    print(f"Processing: {image_path}")
    image = cv2.imread(image_path)
    
    # Resize for faster processing and better edge detection
    target_height = 800.0
    ratio = image.shape[0] / target_height
    orig = image.copy()
    
    if ratio > 1:
        image_small = cv2.resize(image, (int(image.shape[1] / ratio), int(target_height)))
    else:
        image_small = image.copy()
        ratio = 1.0

    # Convert to grayscale
    gray = cv2.cvtColor(image_small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # TUNING 1: Initial value: 200. Final value: 15
    edged = cv2.Canny(gray, 10, 15)
    
    # TUNING 2: Increase dilation from 2 to 3 to close gaps in the edge
    edged = cv2.dilate(edged, None, iterations=3)
    edged = cv2.erode(edged, None, iterations=1)

    if debug:
        cv2.imwrite(f"debug_edged_{os.path.basename(image_path)}", edged)
        print("Debug: Saved edge detection map.")

    # Find contours
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    image_area = image_small.shape[0] * image_small.shape[1]
    screenCnt = None
    
    for i, c in enumerate(cnts):
        # TUNING 3: Filter small noise. Contour must be > 5% of image area.
        if cv2.contourArea(c) < 0.05 * image_area:
            if debug:
                print(f"Debug: Contour #{i} skipped (Area too small: {cv2.contourArea(c):.2f})")
            continue

        # Approximate the contour to a polygon
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if debug:
            print(f"Debug: Contour #{i} | Area: {cv2.contourArea(c):.2f} | Peri: {peri:.2f} | Approx pts: {len(approx)}")

        # Standard check
        if len(approx) == 4:
            screenCnt = approx
            if debug: print(f"Debug: Selected Contour #{i} (Standard)")
            break
        
        # Fallback: Try convex hull
        hull = cv2.convexHull(c)
        peri_hull = cv2.arcLength(hull, True)
        approx_hull = cv2.approxPolyDP(hull, 0.02 * peri_hull, True)
        
        if debug:
             print(f"Debug:   -> Hull Approx pts: {len(approx_hull)}")

        if len(approx_hull) == 4:
            screenCnt = approx_hull
            if debug: print(f"Debug: Selected Contour #{i} (Hull Fallback)")
            break
            
        # TUNING 4: Loose Hull Fallback for large shapes (likely the paper)
        # If it's big (>20% screen) and we still haven't found 4 points, try a coarser approx
        if cv2.contourArea(c) > 0.20 * image_area:
             approx_hull_loose = cv2.approxPolyDP(hull, 0.05 * peri_hull, True)
             if len(approx_hull_loose) == 4:
                 screenCnt = approx_hull_loose
                 if debug: print(f"Debug: Selected Contour #{i} (Loose Hull Fallback)")
                 break
            
    if screenCnt is None:
        print(f"  Warning: Could not find a clear 4-point rectangle in {image_path}.")
        if debug:
            debug_img = image_small.copy()
            cv2.drawContours(debug_img, cnts, -1, (0, 0, 255), 2)
            cv2.imwrite(f"debug_contours_{os.path.basename(image_path)}", debug_img)
        return

    if debug:
        debug_img = image_small.copy()
        cv2.drawContours(debug_img, cnts, -1, (0, 0, 255), 2)
        cv2.drawContours(debug_img, [screenCnt], -1, (0, 255, 0), 3)
        cv2.imwrite(f"debug_contours_{os.path.basename(image_path)}", debug_img)

    # Apply the transform to the original high-res image
    warped = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio, padding=10)

    # Save the result
    folder, filename = os.path.split(image_path)
    name, ext = os.path.splitext(filename)
    output_path = os.path.join(folder, f"{name}_clean{ext}")
    
    # Save with specific JPEG quality to match source
    cv2.imwrite(output_path, warped, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  Saved: {output_path}")

if __name__ == "__main__":
    # You can pass file paths as arguments, or it defaults to the test file
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        files = ["./test/test.jpg"]

    for f in files:
        process_image(f, debug=True)
