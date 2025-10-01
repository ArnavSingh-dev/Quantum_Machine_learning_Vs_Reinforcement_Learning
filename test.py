import tkinter as tk
import collections

CELL_SIZE = 30
MAZE_WALL_COLOR = "dark slate gray"
MAZE_PATH_COLOR = "gray50" 
DOT_COLOR_CLASSICAL = "yellow"
DOT_COLOR_QUANTUM = "yellow"
ARROW_COLOR = "red" 
EXIT_ARROW_COLOR = "green" 
TEXT_COLOR = "white"
TITLE_COLOR = "gold"
DESCRIPTION_BG_COLOR = "black"
WINDOW_BG_COLOR = "gray30"

TRAIL_COLOR_CLASSICAL = "SlateGray3" 
VISITED_CELL_COLOR_CLASSICAL = "orange red" 

maze_layout = [
    [1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,0,1,0,0,0,0,0,1,0,0,0,1], 
    [1,0,1,0,1,1,1,0,1,0,1,0,1],
    [1,0,0,0,1,0,0,0,0,0,1,0,1],
    [1,0,1,1,1,0,1,1,1,1,1,0,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,1,1,1,1,1,1,1,1,1,1,0,1], 
    [1,1,1,1,1,1,1,1,1,1,1,1,1]
]

MAZE_ROWS = len(maze_layout)
MAZE_COLS = len(maze_layout[0])

START_POS = (MAZE_ROWS - 2, MAZE_COLS - 2)
END_POS = (1, 1)

ANIMATION_DELAY_CLASSICAL = 150
ANIMATION_DELAY_QUANTUM = 100

def draw_maze(canvas, maze_data, offset_x, offset_y, label=""):
    """Draws the maze structure and tags path cells for coloring."""
    rows = len(maze_data)
    cols = len(maze_data[0])
    for r in range(rows):
        for c in range(cols):
            x1 = offset_x + c * CELL_SIZE
            y1 = offset_y + r * CELL_SIZE
            x2 = x1 + CELL_SIZE
            y2 = y1 + CELL_SIZE
            if maze_data[r][c] == 1:
                canvas.create_rectangle(x1, y1, x2, y2, fill=MAZE_WALL_COLOR, outline=MAZE_WALL_COLOR)
            else:
                
                canvas.create_rectangle(x1, y1, x2, y2, fill=MAZE_PATH_COLOR, outline=MAZE_PATH_COLOR, tags=f"cell_{label}_{r}_{c}")
    
    canvas.create_text(
        offset_x + (cols * CELL_SIZE) / 2,
        offset_y + (rows * CELL_SIZE) + 20,
        text=label,
        font=("Arial", 16, "bold"),
        fill=TEXT_COLOR
    )

def draw_arrow(canvas, x, y, direction="up", color="red", length=CELL_SIZE*0.8, head_size=CELL_SIZE*0.3):
    x_center = x + CELL_SIZE / 2
    y_center = y + CELL_SIZE / 2
    if direction == "up":
        canvas.create_line(x_center, y_center + length/2, x_center, y_center - length/2, fill=color, width=3, arrow=tk.LAST, arrowshape=(head_size, head_size+2, head_size/2))

class ClassicalSolver:
    def __init__(self, canvas, maze_data, start_pos, end_pos, offset_x, offset_y, maze_label="A"):
        self.canvas = canvas
        self.maze_data = maze_data
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.maze_label = maze_label

        self.dot_id = None
        self.current_pos = self.start_pos
        
        self.dfs_stack = []  
        self.visited_cells_for_expansion = set() 
        self.current_path_taken = [] 

        self.path_found = False
        self.search_complete = False

        self._initialize_search()

        start_x_px = self.offset_x + self.start_pos[1] * CELL_SIZE
        start_y_px = self.offset_y + self.start_pos[0] * CELL_SIZE
        draw_arrow(self.canvas, start_x_px, start_y_px, direction="up", color=ARROW_COLOR)

        end_x_px = self.offset_x + self.end_pos[1] * CELL_SIZE
        end_y_px = self.offset_y + self.end_pos[0] * CELL_SIZE
        draw_arrow(self.canvas, end_x_px, end_y_px, direction="up", color=EXIT_ARROW_COLOR)
        
        self._draw_dot_and_color_cell(self.current_pos, TRAIL_COLOR_CLASSICAL)

    def _get_valid_neighbors(self, r, c):
        neighbors = []
        
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < MAZE_ROWS and 0 <= nc < MAZE_COLS and self.maze_data[nr][nc] == 0:
                neighbors.append((nr, nc))
        return iter(neighbors)

    def _initialize_search(self):
        self.current_pos = self.start_pos
        self.dfs_stack.append((self.start_pos, self._get_valid_neighbors(self.start_pos[0], self.start_pos[1])))
        self.visited_cells_for_expansion.add(self.start_pos)
        self.current_path_taken = [self.start_pos]

    def _draw_dot_and_color_cell(self, pos, cell_color_override=None):
        if self.dot_id:
            self.canvas.delete(self.dot_id)
        
        r, c = pos
        x1_dot = self.offset_x + c * CELL_SIZE + CELL_SIZE * 0.15
        y1_dot = self.offset_y + r * CELL_SIZE + CELL_SIZE * 0.15
        x2_dot = x1_dot + CELL_SIZE * 0.7
        y2_dot = y1_dot + CELL_SIZE * 0.7
        self.dot_id = self.canvas.create_oval(x1_dot, y1_dot, x2_dot, y2_dot, fill=DOT_COLOR_CLASSICAL, outline=DOT_COLOR_CLASSICAL)

        tag = f"cell_{self.maze_label}_{r}_{c}"
        cell_item = self.canvas.find_withtag(tag)
        if cell_item:
            color_to_use = cell_color_override if cell_color_override else TRAIL_COLOR_CLASSICAL
            self.canvas.itemconfig(cell_item[0], fill=color_to_use)

    def animate(self):
        if self.search_complete:
            return

        if not self.dfs_stack: 
            self.search_complete = True
            if self.path_found:
                print("Classical Maze A: Path found!")
                
                self._draw_dot_and_color_cell(self.end_pos, VISITED_CELL_COLOR_CLASSICAL) 
            else:
                print("Classical Maze A: No path found after exploration.")
                
                self._draw_dot_and_color_cell(self.current_pos) 
            return

        current_node_pos, neighbor_iterator = self.dfs_stack[-1]
        
        moved_forward = False
        for next_neighbor_pos in neighbor_iterator:
            if next_neighbor_pos not in self.visited_cells_for_expansion:
                self.visited_cells_for_expansion.add(next_neighbor_pos)
                self.current_pos = next_neighbor_pos
                self.current_path_taken.append(next_neighbor_pos)
                
                if self.current_pos == self.end_pos:
                    self.path_found = True
                    self.search_complete = True 
                    
                    for pos_on_path in self.current_path_taken:
                        self._draw_dot_and_color_cell(pos_on_path, VISITED_CELL_COLOR_CLASSICAL)
                    self._draw_dot_and_color_cell(self.end_pos, VISITED_CELL_COLOR_CLASSICAL) 
                    self.canvas.after(ANIMATION_DELAY_CLASSICAL, self.animate) 
                    return

                self._draw_dot_and_color_cell(self.current_pos, TRAIL_COLOR_CLASSICAL)
                self.dfs_stack.append((next_neighbor_pos, self._get_valid_neighbors(next_neighbor_pos[0], next_neighbor_pos[1])))
                moved_forward = True
                break 
        
        if not moved_forward and not self.path_found: 
            self.dfs_stack.pop()
            if self.current_path_taken:
                self.current_path_taken.pop() 
            
            if self.dfs_stack: 
                self.current_pos = self.dfs_stack[-1][0]
                self._draw_dot_and_color_cell(self.current_pos) 
            
        if not self.search_complete:
            self.canvas.after(ANIMATION_DELAY_CLASSICAL, self.animate)

class QuantumSolver:
    def __init__(self, canvas, maze_data, start_pos, end_pos, offset_x, offset_y, maze_label="B"):
        self.canvas = canvas
        self.maze_data = maze_data
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.maze_label = maze_label 
        
        self.queue = collections.deque([self.start_pos])
        self.visited_in_bfs = {self.start_pos} 
        self.dot_objects = {} 

        self.reached_end_wave = False 
        self.exploration_complete = False

        start_x_px = self.offset_x + self.start_pos[1] * CELL_SIZE
        start_y_px = self.offset_y + self.start_pos[0] * CELL_SIZE
        draw_arrow(self.canvas, start_x_px, start_y_px, direction="up", color=ARROW_COLOR)

        end_x_px = self.offset_x + self.end_pos[1] * CELL_SIZE
        end_y_px = self.offset_y + self.end_pos[0] * CELL_SIZE
        draw_arrow(self.canvas, end_x_px, end_y_px, direction="up", color=EXIT_ARROW_COLOR)

        self._draw_quantum_dot(self.start_pos)

    def _draw_quantum_dot(self, pos, is_end_dot=False):
        r, c = pos
        
        if pos in self.dot_objects and not is_end_dot:
            return
        if pos in self.dot_objects and is_end_dot: 
            self.canvas.itemconfig(self.dot_objects[pos], fill=VISITED_CELL_COLOR_CLASSICAL, outline=VISITED_CELL_COLOR_CLASSICAL)
            return

        x1 = self.offset_x + c * CELL_SIZE + CELL_SIZE * 0.15
        y1 = self.offset_y + r * CELL_SIZE + CELL_SIZE * 0.15
        x2 = x1 + CELL_SIZE * 0.7
        y2 = y1 + CELL_SIZE * 0.7
        
        fill_color = VISITED_CELL_COLOR_CLASSICAL if is_end_dot else DOT_COLOR_QUANTUM
        dot_id = self.canvas.create_oval(x1, y1, x2, y2, fill=fill_color, outline=fill_color)
        self.dot_objects[pos] = dot_id

    def animate(self):
        if self.exploration_complete:
            return

        if not self.queue:
            self.exploration_complete = True
            if self.reached_end_wave:
                print("Quantum Maze B: Exploration wave complete, exit was reached.")
            else:
                print("Quantum Maze B: Exploration complete, exit not reached.")
            return

        new_front_candidates = []
        for _ in range(len(self.queue)): 
            curr_r, curr_c = self.queue.popleft()

            if (curr_r, curr_c) == self.end_pos and not self.reached_end_wave:
                self.reached_end_wave = True 
                self._draw_quantum_dot((curr_r, curr_c), is_end_dot=True) 

            for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]: 
                next_r, next_c = curr_r + dr, curr_c + dc
                
                if 0 <= next_r < MAZE_ROWS and \
                   0 <= next_c < MAZE_COLS and \
                   self.maze_data[next_r][next_c] == 0 and \
                   (next_r, next_c) not in self.visited_in_bfs:
                    
                    self.visited_in_bfs.add((next_r, next_c)) 
                    new_front_candidates.append((next_r, next_c))
                    is_end = (next_r, next_c) == self.end_pos
                    self._draw_quantum_dot((next_r, next_c), is_end_dot=is_end)
                    if is_end and not self.reached_end_wave: 
                        self.reached_end_wave = True

        for pos in new_front_candidates: 
            self.queue.append(pos)
        
        if not self.exploration_complete:
            self.canvas.after(ANIMATION_DELAY_QUANTUM, self.animate)

def main():
    root = tk.Tk()
    root.title("Quantum Maze Visualization")
    root.configure(bg=WINDOW_BG_COLOR)

    text_area_height = 120 
    maze_area_height = MAZE_ROWS * CELL_SIZE + 40
    credit_height = 30
    total_height = text_area_height + maze_area_height + credit_height + 60

    maze_width_px = MAZE_COLS * CELL_SIZE
    canvas_width = maze_width_px * 2 + 100

    canvas = tk.Canvas(root, width=canvas_width, height=total_height, bg=WINDOW_BG_COLOR, highlightthickness=0)
    canvas.pack(pady=20, padx=20)

    title_y = 30
    canvas.create_text(
        canvas_width / 2, title_y,
        text="Quantum Maze",
        font=("Arial", 28, "bold"),
        fill=TITLE_COLOR
    )
    
    desc_text = (
        "Quantum computers take advantage of quantum phenomena, such\n"
        "as superposition and entanglement; they can process many inputs\n"
        "simultaneously instead of having to go through them\n"
        "one by one like a conventional machine."
    )
    desc_box_width = 600
    desc_box_height = 70
    desc_box_x1 = (canvas_width - desc_box_width) / 2
    desc_box_y1 = title_y + 25
    desc_box_x2 = desc_box_x1 + desc_box_width
    desc_box_y2 = desc_box_y1 + desc_box_height
    
    canvas.create_rectangle(desc_box_x1, desc_box_y1, desc_box_x2, desc_box_y2, fill=DESCRIPTION_BG_COLOR, outline="gray60")
    canvas.create_text(
        canvas_width / 2,
        desc_box_y1 + desc_box_height / 2,
        text=desc_text,
        font=("Arial", 11),
        fill=TEXT_COLOR,
        justify=tk.CENTER
    )

    maze_offset_y = text_area_height + 30

    offset_A_x = 50
    draw_maze(canvas, maze_layout, offset_A_x, maze_offset_y, label="A")
    classical_solver = ClassicalSolver(canvas, maze_layout, START_POS, END_POS, offset_A_x, maze_offset_y, maze_label="A")
    
    offset_B_x = offset_A_x + MAZE_COLS * CELL_SIZE + 50
    draw_maze(canvas, maze_layout, offset_B_x, maze_offset_y, label="B")
    quantum_solver = QuantumSolver(canvas, maze_layout, START_POS, END_POS, offset_B_x, maze_offset_y, maze_label="B")

    credit_y = total_height - 15
    canvas.create_rectangle(canvas_width - 215, credit_y - 12, canvas_width -10, credit_y + 12, fill="black", outline="gray60")
    canvas.create_text(
        canvas_width - 115, credit_y,
        text="⁂ Fermilab\nOffice of Education and Public Outreach",
        font=("Arial", 8),
        fill=TEXT_COLOR,
        anchor=tk.CENTER,
        justify=tk.CENTER
    )
    
    root.after(500, classical_solver.animate)
    root.after(500, quantum_solver.animate)

    root.mainloop()

if __name__ == "__main__":
    main()
