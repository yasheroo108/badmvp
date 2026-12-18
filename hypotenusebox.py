import mediapipe as mp
import cv2
import numpy as np 
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import streamlit as st

count = 0
latest_result = None
counter = 0

overlay = cv2.imread("poop.png", cv2.IMREAD_UNCHANGED)


overlay = cv2.resize(overlay, (360, 360))

frame_placeholder = st.empty()

def callback(result, output_image, timestamp_ms):
    # each face is a seperate list result in result
    
    global count
    global latest_result
        
    latest_result = result.face_landmarks

# cv2.namedWindow("webcam", cv2.WINDOW_NORMAL)
# cv2.resizeWindow("webcam", 1300, 1000)



run_feed = True

options = vision.FaceLandmarkerOptions(
    base_options = python.BaseOptions(model_asset_path="face_landmarker.task"), # args. are model path and whether to use CPU or GPU
    running_mode = python.vision.RunningMode.LIVE_STREAM, # running mode can be video, image, or livestream,
    # num faces is default 1
    num_faces=3,
    result_callback=callback # required
)

feed = cv2.VideoCapture(0) # 0 is camera index

detector = vision.FaceLandmarker.create_from_options(options)

try:
    while run_feed:
        ret, frame = feed.read()
        
        if not ret:
            break

        h, w = frame.shape[:2]

        # preoverlay = np.zeros((h, w, 4), dtype=np.uint8)

        # mediapipe uses rgb, so much convert frame to rgb, cuz all frames (from opencv) are originally in brg
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #ctv means convert

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data= rgb_frame) # apparently this must be in srgbima
        timestamp = int(time.time()* 1000) # timestamp is needed in MS for livestream

        detector.detect_async(mp_image, timestamp)

        # 10-152, 323-93
#352-123
        if latest_result != None:
            for face in latest_result:
                #A - 350
                # B - 121
                # C - 391
                # D 165
                
                # TOP p - 251, q - 21, SET TO 10
                #  r  - 379, t - 150, swet to 152


                # PQ
                Px, Py = face[251].x * w, h - (face[251].y * h)
                Qx, Qy = face[21].x * w, h - (face[21].y * h)
                poix, poiy = face[10].x*w, h - (face[10].y * h)

                m = (Py - Qy) / (Px - Qx)
                y_int = (poiy) - m*poix

                PQ = {
                    "m" : m,
                    "y_int" : y_int
                }

                # RT
                Rx, Ry = face[379].x * w, h - (face[379].y * h)
                Tx, Ty = face[150].x * w, h - (face[150].y * h)
                poix, poiy  = face[152].x * w, h - (face[152].y * h)

                m = (Ry - Ty) / (Rx - Tx)
                y_int = (poiy) - m * poix

                RT = {
                    "m" : m,
                    "y_int" : y_int
                }



                # AD
                Ax, Ay = face[350].x * w, h - (face[350].y * h)

                Dx, Dy = face[39].x *w, h - (face[39].y * h)

                m = (Ay - Dy)/(Ax - Dx)
                y_int = (Ay) - m * (Ax)

                AD = {
                    "m" : m,
                    "y_int" : y_int
                }

                #CB

                Cx, Cy = face[269].x * w, h - (face[269].y * h)

                Bx, By = face[121].x * w, h - (face[121].y * h)

                m = (Cy - By)/(Cx - Bx)
                y_int = (Cy) - m * (Cx)

                CB = {
                    "m" : m,
                    "y_int" : y_int
                }



                # TL

                TLx = (AD["y_int"] - PQ["y_int"]) / (PQ["m"] - AD["m"])
                TLy = h - (AD["m"] * TLx + AD["y_int"])
                TL = (int(TLx), int(TLy))


                #TR
                TRx = (CB["y_int"] - PQ["y_int"]) / (PQ["m"] - CB["m"])
                TRy = h -(CB["m"] * TRx + CB["y_int"])
                TR = (int(TRx), int(TRy))

                #BL
                BLx = (CB["y_int"] - RT["y_int"]) / (RT["m"] - CB["m"])
                BLy = h - (CB["m"] * BLx + CB["y_int"])
                BL = (int(BLx), int(BLy))

                #BR
                BRx = (AD["y_int"] - RT["y_int"]) / (RT["m"] - AD["m"])
                BRy = h - (AD["m"] * BRx + AD["y_int"])
                BR = (int(BRx), int(BRy))

                # for i in [TL, TR, BL, BR]:
                #     cv2.circle(frame, (i[0], i[1]), 2, (0, 255, 0), 1)

                transform_points = np.array([
                    [TL], 
                    [TR], 
                    [BR], 
                    [BL]], 
                    dtype=np.float32)

                selected_points = np.array([
                    [(0, 0)],
                    [(360, 0)],
                    [(360, 360)],
                    [(0, 360)]
                ])


                preoverlay = np.zeros((h, w, 4), dtype=np.uint8)

                preoverlay[0 : 360, 0 : 360] = overlay

                H, mask = cv2.findHomography(selected_points, transform_points)

                warped_overlay = cv2.warpPerspective(preoverlay, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

                dummy_array = np.ones((h, w))*255
                
                edited_frame = np.dstack([frame, dummy_array])

                alpha_warped_overlay = warped_overlay[:,:,3] / 255.0 # idk how this works

                alpha_image = 1 - alpha_warped_overlay

                for c in range(0, 3):

                    frame[0:h, 0:w, c] = ((alpha_image*frame[0:h, 0:w, c])) + (alpha_warped_overlay*(warped_overlay[:, :, c]))






                
                # frame = cv2.flip(frame, 1)
            
        
        frame = cv2.resize(frame, (1280, 960))
        cv2.imshow("webcam", frame) # takes parameters of window name and frame:img

        


        if cv2.waitKey(1) & 0xFF == ord('q'): # idk what this is but it works
            break
        

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB")
        
finally: 
    run_feed = False
    feed.release() # good practice // apparently// closes video and frees up memeory?
    cv2.destroyAllWindows()

    # print(preoverlay.shape, warped_overlay.shape, overlay.shape)
    print(frame.shape)
