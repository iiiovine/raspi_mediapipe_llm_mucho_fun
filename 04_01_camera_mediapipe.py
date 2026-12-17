#!/usr/bin/env python3
"""Simple OAK-D Pro RGB preview using DepthAI and OpenCV."""

import cv2
import depthai as dai


def main():
    try:
        with dai.Pipeline() as pipeline:
            camera = pipeline.create(dai.node.Camera).build(
                dai.CameraBoardSocket.CAM_A
            )
            output = camera.requestOutput(
                size=(1280, 720),
                type=dai.ImgFrame.Type.BGR888i,
                fps=30,
            )
            queue = output.createOutputQueue()
            pipeline.start()

            print("OAK-D Pro initialized as webcam!")
            print("Press 'q' to quit")

            while pipeline.isRunning():
                message = queue.tryGet()
                if message is not None:
                    cv2.imshow("OAK-D Pro", message.getCvFrame())
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

