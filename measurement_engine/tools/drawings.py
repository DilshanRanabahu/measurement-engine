import cv2
import numpy as np

class DrawTool:
    def __init__(self):
        self.colors = {
            'red': (0, 0, 255),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'yellow': (0, 255, 255),
            'cyan': (255, 255, 0),
            'magenta': (255, 0, 255),
            'white': (255, 255, 255),
            'black': (0, 0, 0)
            # Add more colors as needed
        }

    def draw_bbox(self, image, bbox, color='red', thickness=2):
        """
        Draws a bounding box on the image.

        Args:
            image (ndarray): The image on which to draw.
            bbox (tuple): The bounding box specified as (x_min, y_min, x_max, y_max).
            color (str): The color name to use for drawing the bbox. Default is 'red'.
            thickness (int): The thickness of the box line. Default is 2.
        """
        if color not in self.colors:
            color = 'red'
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), self.colors[color], thickness)
        return image

    def draw_point(self, image, point, color='blue', small_radius=5, large_radius=20, thickness=2):
        """
        Draws a filled small point and a larger circle around it.

        Args:
            image (ndarray): The image on which to draw.
            point (tuple): The point specified as (x, y).
            color (str): The color name to use for drawing. Default is 'blue'.
            small_radius (int): The radius of the small filled circle. Default is 2.
            large_radius (int): The radius of the larger circle. Default is 5.
            thickness (int): The thickness of the larger circle line. Default is 2.
        """
        if color not in self.colors:
            color = 'blue'
        cv2.circle(image, point, small_radius, self.colors[color], -1)
        cv2.circle(image, point, large_radius, self.colors[color], thickness)
        return image
    

    def draw_points(self, image, points, color='blue', small_radius=2, large_radius=5, thickness=2):
        """
        Draws a list of points with a small filled circle and a larger circle around each.

        Args:
            image (ndarray): The image on which to draw.
            points (list of tuples): List of points specified as [(x1, y1), (x2, y2), ...].
            color (str): The color name to use for drawing. Default is 'blue'.
            small_radius (int): The radius of the small filled circle. Default is 2.
            large_radius (int): The radius of the larger circle. Default is 5.
            thickness (int): The thickness of the larger circle line. Default is 2.
        """
        if color not in self.colors:
            color = 'blue'
        
        for point in points:
            if not (isinstance(point, tuple) and len(point) == 2):
                raise ValueError("Each point must be a tuple of (x, y).")
            
            x, y = point
            cv2.circle(image, (x, y), small_radius, self.colors[color], -1)
            cv2.circle(image, (x, y), large_radius, self.colors[color], thickness)
        return image


    def draw_circle(self, image, center, radius=10, color='green', thickness=2):
        """
        Draws a circle on the image.

        Args:
            image (ndarray): The image on which to draw.
            center (tuple): The center of the circle specified as (x, y).
            radius (int): The radius of the circle. Default is 10.
            color (str): The color name to use for drawing the circle. Default is 'green'.
            thickness (int): The thickness of the circle line. Default is 2.
        """
        if color not in self.colors:
            color = 'green'
        cv2.circle(image, center, radius, self.colors[color], thickness)
        return image

    def draw_contour(self, image, contour, color='cyan', thickness=2):
        """
        Draws a contour on the image.

        Args:
            image (ndarray): The image on which to draw.
            contour (ndarray): The contour points as a numpy array.
            color (str): The color name to use for drawing the contour. Default is 'cyan'.
            thickness (int): The thickness of the contour line. Default is 2.
        """
        if color not in self.colors:
            color = 'cyan'
        cv2.drawContours(image, [contour], -1, self.colors[color], thickness)
        return image

    def draw_air_line(self, image, point1, point2, color='yellow', thickness=2):
        """
        Draws a line between two points and marks the points.

        Args:
            image (ndarray): The image on which to draw.
            point1 (tuple): The first point specified as (x, y).
            point2 (tuple): The second point specified as (x, y).
            color (str): The color name to use for drawing the line. Default is 'yellow'.
            thickness (int): The thickness of the line. Default is 2.
        """
        if color not in self.colors:
            color = 'yellow'
        cv2.line(image, point1, point2, self.colors[color], thickness)
        self.draw_point(image, point1, color)
        self.draw_point(image, point2, color)
        return image

    def draw_contour_line(self, image, contour_line, color='red', thickness=5):
        """
        Draws a contour line by connecting consecutive points.

        Args:
            image (ndarray): The image on which to draw.
            contour_line (ndarray): The contour points as a numpy array.
        """
        for i in range(len(contour_line) - 1):
            start_point = tuple(contour_line[i])
            end_point = tuple(contour_line[i + 1])
            cv2.line(image, start_point, end_point, self.colors[color], thickness=thickness)
        return image
