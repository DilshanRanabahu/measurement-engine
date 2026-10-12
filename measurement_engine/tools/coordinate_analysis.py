import numpy as np

class CoordinateAnalyzer:
    def __init__(self):
        pass

    def nearest_coordinates(self, coord_list, given_coord, num_nearest=1):
        """
        Finds the nearest coordinates to a given coordinate from a list, ignoring the given coordinate
        if it is present in the list.

        Parameters:
            given_coord (tuple): The coordinate to find the nearest points to.
            coord_list (list of tuples): A list of coordinates (x, y).
            num_nearest (int): The number of nearest coordinates to return.

        Returns:
            list of tuples: The nearest coordinates to the given point, excluding the given coordinate.
        """
        # Filter out the given coordinate if it's in the list
        filtered_coords = [coord for coord in coord_list if coord != given_coord]

        if not filtered_coords or num_nearest < 1:
            return []

        distances = np.array([np.linalg.norm(np.array(coord) - np.array(given_coord)) for coord in filtered_coords])
        nearest_indices = distances.argsort()[:num_nearest]
        nearest_coords = [filtered_coords[i] for i in nearest_indices]

        return nearest_coords


    def nearest_bisection_search(self, coord_list, given_coord):
        """
        Finds the nearest coordinates to the left and right of a given coordinate using NumPy,
        ignoring the given coordinate if it is present in the list.

        Args:
            coord_list (list of tuples): A list of coordinates represented as (x, y) tuples.
            given_coord (tuple): The target coordinate represented as (x, y).

        Returns:
            list: A list containing the nearest left and right coordinates to the given coordinate.
            bool: False if no valid left or right coordinates are found or if coord_list has fewer than 2 elements.
        """
        # Filter out the given coordinate if it's in the list
        filtered_coords = [coord for coord in coord_list if coord != given_coord]

        if len(filtered_coords) < 2:
            return False

        coords = np.array(filtered_coords)
        given_x = given_coord[0]
        left_coords = coords[coords[:, 0] < given_x]
        right_coords = coords[coords[:, 0] > given_x]

        if not left_coords.size or not right_coords.size:
            return False

        left_nearest = left_coords[np.argmin(np.linalg.norm(left_coords - given_coord, axis=1))]
        right_nearest = right_coords[np.argmin(np.linalg.norm(right_coords - given_coord, axis=1))]

        return [tuple(left_nearest), tuple(right_nearest)]



    def euclidean_distance(self, point1, point2):
        """
        Calculates the Euclidean distance between two points in 2D space.

        Parameters:
            point1 (tuple): The first point as a tuple of (x, y) coordinates.
            point2 (tuple): The second point as a tuple of (x, y) coordinates.

        Returns:
            float: The Euclidean distance between the two points.
        """
        return np.linalg.norm(np.array(point1) - np.array(point2))
    

    def find_midpoint(self, coordinate_list):
        """
        Calculates the midpoint of a list of 2D coordinates.

        This function takes a list of (x, y) coordinates and computes the midpoint by
        averaging the x and y values of all the coordinates in the list. The resulting 
        midpoint is returned as a tuple of integers.

        Parameters:
        coordinate_list (list of tuples): A list of tuples, where each tuple represents 
                                        a coordinate in the form (x, y).

        Returns:
        tuple: The midpoint of the given coordinates as a tuple (x, y). If the list is 
            empty, the function returns None.
        """
        if not coordinate_list:
            return None  # Return None if the list is empty

        sum_x = sum(coord[0] for coord in coordinate_list)
        sum_y = sum(coord[1] for coord in coordinate_list)
        n = len(coordinate_list)

        midpoint = (int(sum_x / n), int(sum_y / n))
        return midpoint


    def find_extreme_points(self, coordinate_list, directions):
        """
        Finds the leftmost, rightmost, upmost, and downmost points in a list of 2D coordinates.

        Parameters:
        coordinate_list (list of tuples): A list of tuples, where each tuple represents 
                                        a coordinate in the form (x, y).
        directions (list of str): A list of directions to find the extreme points. 
                                Accepted values are 'left', 'right', 'up', and 'down'.

        Returns:
        dict: A dictionary where keys are the directions provided and values are the coordinates 
            that represent the extreme points in those directions.
            Returns an empty dictionary if the list is empty or if the directions are invalid.
        """
        if not coordinate_list:
            return {}  # Return an empty dictionary if the list is empty

        extreme_points = {}

        if 'left' in directions:
            extreme_points['left'] = min(coordinate_list, key=lambda coord: coord[0])
        if 'right' in directions:
            extreme_points['right'] = max(coordinate_list, key=lambda coord: coord[0])
        if 'up' in directions:
            extreme_points['up'] = min(coordinate_list, key=lambda coord: coord[1])
        if 'down' in directions:
            extreme_points['down'] = max(coordinate_list, key=lambda coord: coord[1])

        return extreme_points


    def find_intersection(self, line1, line2):
        """
        Finds the intersection point of two lines given by pairs of coordinates.

        Parameters:
            line1 (tuple of tuples): The first line represented by two points ((x1, y1), (x2, y2)).
            line2 (tuple of tuples): The second line represented by two points ((x3, y3), (x4, y4)).

        Returns:
            tuple: The intersection point as a tuple (x, y), or None if the lines are parallel or coincident.
        """
        (x1, y1), (x2, y2) = line1
        (x3, y3), (x4, y4) = line2
        A1, B1, C1 = y2 - y1, x1 - x2, (y2 - y1) * x1 + (x1 - x2) * y1
        A2, B2, C2 = y4 - y3, x3 - x4, (y4 - y3) * x3 + (x3 - x4) * y3

        determinant = A1 * B2 - A2 * B1
        if determinant == 0:
            return None  # Lines are parallel or coincident

        x = (B2 * C1 - B1 * C2) / determinant
        y = (A1 * C2 - A2 * C1) / determinant

        return (x, y)


    def rotate_line(self, point1, point2, angle_degrees):
        """
        Rotates a line defined by two points around the first point by a given angle.

        Parameters:
            point1 (tuple): The first coordinate as (x1, y1).
            point2 (tuple): The second coordinate as (x2, y2).
            angle_degrees (float): The angle by which to rotate the line, in degrees.

        Returns:
            tuple: The rotated second coordinate as (x2_rotated, y2_rotated).
        """
        angle_radians = np.radians(angle_degrees)
        point2_translated = np.array(point2) - np.array(point1)

        rotation_matrix = np.array([
            [np.cos(angle_radians), -np.sin(angle_radians)],
            [np.sin(angle_radians), np.cos(angle_radians)]
        ])

        point2_rotated_translated = np.dot(rotation_matrix, point2_translated)
        point2_rotated = point2_rotated_translated + np.array(point1)
        return [point1, tuple(point2_rotated)]


    def nearest_to_both(self, coord1, coord2, coord_list):
        """
        Finds the coordinate in a list that is nearest to both of the given coordinates.

        Parameters:
            coord1 (tuple): The first reference coordinate as a tuple (x, y).
            coord2 (tuple): The second reference coordinate as a tuple (x, y).
            coord_list (list of tuples): A list of coordinates to search through.

        Returns:
            tuple: The coordinate from the list that is closest to both coord1 and coord2.
        """
        if not coord_list:
            return None

        distances_to_coord1 = np.linalg.norm(np.array(coord_list) - np.array(coord1), axis=1)
        distances_to_coord2 = np.linalg.norm(np.array(coord_list) - np.array(coord2), axis=1)
        max_distances = np.maximum(distances_to_coord1, distances_to_coord2)
        best_index = np.argmin(max_distances)
        
        return coord_list[best_index]
    

    def roi_to_larger(self, coordinates, roi_origin):
        """
        Converts coordinates from an ROI to their corresponding positions in the larger image by adding the ROI's origin offsets.
        Parameters:
            coordinates (tuple or list of tuples): A coordinate (x, y) or a list of such coordinates within the ROI.
            roi_origin (tuple): (x_offset, y_offset) representing the top-left corner of the ROI in the larger image.

        Returns:
            tuple or list of tuples: Adjusted coordinate(s) in the larger image coordinate system.
        """
        def adjust_coordinate(coord):
            x = int(coord[0]) + int(roi_origin[0])
            y = int(coord[1]) + int(roi_origin[1])
            return (x, y)

        if isinstance(coordinates, (list, tuple)):
            if len(coordinates) == 2 and isinstance(coordinates[0], (int, float)):
                # Single coordinate tuple
                return adjust_coordinate(coordinates)
            else:
                # List of coordinates
                return [adjust_coordinate(coord) for coord in coordinates]
        else:
            raise TypeError("Coordinates must be a coordinate tuple or a list of coordinate tuples")
        

    def calculate_contour_length(self, contour_line):
        """
        Calculates the total length of a contour line defined by a sequence of coordinates using NumPy for high speed.
        Args:
            contour_line (ndarray or list): The contour points as a numpy array or list of tuples/lists.
        Returns:
            float: The total length of the contour line.
        """
        contour_array = np.array(contour_line, dtype=np.float32)

        if contour_array.shape[0] < 2:
            return 0.0 
        deltas = np.diff(contour_array, axis=0)
        distances = np.sqrt((deltas[:, 0])**2 + (deltas[:, 1])**2)
        total_length = np.sum(distances)

        return float(total_length)
    

    def find_angle_two_points(self, p1, p2):
        """
        Calculate the angle between two points relative to the x-axis.
        
        Parameters:
        p1 (tuple): The first point (x1, y1).
        p2 (tuple): The second point (x2, y2).
        
        Returns:
        float: The angle in degrees between the two points relative to the x-axis.
        """
        # Create vectors from the two points
        delta_x = p2[0] - p1[0]
        delta_y = p2[1] - p1[1]
        
        # Calculate the angle in radians and convert it to degrees
        angle_radians = np.arctan2(delta_y, delta_x)
        angle_degrees = np.degrees(angle_radians)
        
        return angle_degrees
