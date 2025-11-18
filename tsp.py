import cv2
import numpy as np
from geopy.distance import geodesic
import argparse
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# Global variables
points = []                     # List of (x, y) pixel coordinates
original_image = None
display_image = None

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(display_image, (x, y), 10, (0, 255, 0), -1)
        cv2.putText(display_image, str(len(points)), (x + 15, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Click cities (press S to solve, R to reset, Q to quit)", display_image)

def pixel_to_latlon(px_x, px_y, img_h, img_w, tl_lat, tl_lon, br_lat, br_lon):
    """Simple linear interpolation assuming no rotation (good enough for screenshots)"""
    lat = tl_lat + (px_y / img_h) * (br_lat - tl_lat)
    lon = tl_lon + (px_x / img_w) * (br_lon - tl_lon)
    return lat, lon

def create_distance_matrix(coords):
    """Create distance matrix in meters using real Earth distances"""
    n = len(coords)
    dist_matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = geodesic(coords[i], coords[j]).meters
                dist_matrix[i][j] = int(dist + 0.5)  # OR-Tools likes integers
    return dist_matrix

def solve_tsp_ortools(distance_matrix):
    """Solve TSP using Google OR-Tools (very fast + high quality)"""
    num_locations = len(distance_matrix)
    if num_locations == 0:
        return None, 0

    # Create routing model
    manager = pywrapcp.RoutingIndexManager(num_locations, 1, 0)  # 1 vehicle, start at 0
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Search strategy: PATH_CHEAPEST_ARC + guided local search
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC)
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    search_parameters.time_limit.seconds = 10  # Adjust for larger instances
    search_parameters.log_search = False

    # Solve
    solution = routing.SolveWithParameters(search_parameters)
    if not solution:
        print("No solution found!")
        return None, 0

    # Extract route
    index = routing.Start(0)
    route = []
    total_distance_meters = 0

    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        route.append(node)
        previous_index = index
        index = solution.Value(routing.NextVar(index))
        total_distance_meters += routing.GetArcCostForVehicle(previous_index, index, 0)

    route.append(route[0])  # Return to start
    total_distance_km = total_distance_meters / 1000.00

    return route[:-1], total_distance_km  # Remove duplicate last node

def draw_route(image, points_px, order):
    img = image.copy()
    n = len(points_px)

    # Draw route lines
    route_points = [points_px[i] for i in order]
    route_points.append(route_points[0])  # close loop
    for i in range(len(route_points)-1):
        cv2.line(img, route_points[i], route_points[i+1], (255, 0, 0), 5)
        # Arrowhead
        dx = route_points[i+1][0] - route_points[i][0]
        dy = route_points[i+1][1] - route_points[i][1]
        length = (dx**2 + dy**2)**0.5
        if length > 0:
            dx /= length
            dy /= length
            arrow_x = route_points[i+1][0] - int(30 * dx)
            arrow_y = route_points[i+1][1] - int(30 * dy)
            cv2.arrowedLine(img, route_points[i+1], (arrow_x, arrow_y), (255, 0, 0), 8, tipLength=0.3)

    # Draw points with numbers
    for i, (x, y) in enumerate(points_px):
        cv2.circle(img, (x, y), 12, (255, 0, 0), -1)
        cv2.putText(img, str(i+1), (x-10, y+10), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)

    return img

def main():
    parser = argparse.ArgumentParser(description="TSP Solver from Google Maps Screenshot using OR-Tools")
    parser.add_argument("image", help="Path to Google Maps screenshot")
    parser.add_argument("--tl", required=True, help="Top-left corner: lat,lon (e.g. 40.7489,-73.9680)")
    parser.add_argument("--br", required=True, help="Bottom-right corner: lat,lon (e.g. 40.7128,-74.0060)")
    args = parser.parse_args()

    global original_image, display_image

    # Parse coordinates
    tl_lat, tl_lon = map(float, args.tl.split(','))
    br_lat, br_lon = map(float, args.br.split(','))

    # Load image
    original_image = cv2.imread(args.image)
    if original_image is None:
        print(f"Error: Cannot load image {args.image}")
        return

    h, w = original_image.shape[:2]
    display_image = original_image.copy()

    print("\nInstructions:")
    print("   Click on all cities/locations")
    print("   Press 's' when finished to solve")
    print("   Press 'r' to reset")
    print("   Press 'q' to quit\n")

    cv2.namedWindow("Click cities (press S to solve, R to reset, Q to quit)")
    cv2.setMouseCallback("Click cities (press S to solve, R to reset, Q to quit)", click_event)
    cv2.imshow("Click cities (press S to solve, R to reset, Q to quit)", display_image)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and len(points) >= 3:
            break
        elif key == ord('r'):
            points.clear()
            display_image = original_image.copy()
            cv2.imshow("Click cities (press S to solve, R to reset, Q to quit)", display_image)
        elif key == ord('q'):
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    # Convert pixel points to lat/lon
    real_coords = []
    for (x, y) in points:
        lat, lon = pixel_to_latlon(x, y, h, w, tl_lat, tl_lon, br_lat, br_lon)
        real_coords.append((lat, lon))

    print(f"\nSolving TSP for {len(points)} cities using Google OR-Tools...")

    # Build distance matrix
    dist_matrix = create_distance_matrix(real_coords)

    # Solve with OR-Tools
    order, total_km = solve_tsp_ortools(dist_matrix)

    if order is None:
        print("Failed to find a solution.")
        return

    # Draw result
    result_img = draw_route(original_image, points, order)

    # Add distance text
    cv2.putText(result_img, f"Optimal Route: {total_km:.1f} km", (30, 80),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(result_img, f"{len(points)} cities", (30, 140),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0), 1)

    # Save and show
    output_name = "TSP_SOLUTION_" + args.image.split('/')[-1]
    cv2.imwrite(output_name, result_img)
    cv2.imshow("Optimal TSP Route (OR-Tools)", result_img)
    print(f"\nSuccess! Optimal route: {total_km:.1f} km")
    print(f"Image saved: {output_name}")
    print(f"Route order: {' → '.join(str(i+1) for i in order)} → 1")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # pip install opencv-python geopy ortools
    main()