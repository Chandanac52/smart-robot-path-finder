import streamlit as st
import numpy as np
import pandas as pd
import joblib

q_table = joblib.load('robot_q_table.pkl')

st.title("Smart Robot Path Finder")

st.write(
    "View the route learned by the robot using Q-Learning."
)


grid_size = 5

start = (0, 0)
goal = (4, 4)
obstacles = [(1, 1), (2, 1), (3, 3)]
actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}
def get_state(position):

    row, col = position

    return row * grid_size + col

def find_path():

    position = start

    path = [start]

    visited = {start}

    for step in range(100):

        state = get_state(position)
        action = np.argmax(q_table[state])

        move = actions[action]

        new_row = position[0] + move[0]
        new_col = position[1] + move[1]

        if not (0 <= new_row < grid_size):
            break

        if not (0 <= new_col < grid_size):
            break

        new_position = (new_row, new_col)

        if new_position in obstacles:
            break

        position = new_position

        path.append(position)

        if position == goal:
            return path

        if position in visited:
            break

        visited.add(position)

    return path


if st.button("Show Learned Robot Path"):

    robot_path = find_path()

    if robot_path[-1] == goal:

        st.success("Robot reached the destination!")

    else:

        st.warning(
            "Robot could not find a complete route. "
            "Please train the Q-Table again."
        )

    st.subheader("Learned Robot Path")

    st.write(robot_path)

    grid = []

    for row in range(grid_size):

        grid_row = []

        for col in range(grid_size):

            position = (row, col)

            if position == start:

                cell = "Start"

            elif position == goal:

                cell = "Goal"

            elif position in obstacles:

                cell = "Obstacle"

            elif position in robot_path:

                cell = "Robot Path"

            else:

                cell = "Empty"

            grid_row.append(cell)

        grid.append(grid_row)
    grid_df = pd.DataFrame(grid)

    st.subheader("Robot Environment")

    st.table(grid_df)

    st.write(
        "Total Steps:", len(robot_path) - 1
    )