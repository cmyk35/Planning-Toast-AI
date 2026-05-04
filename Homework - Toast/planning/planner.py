
import random
from  planning.planning_problem import Planning_Problem 
import heapq
from collections import deque
from itertools import count


class Planner():
    """
        Planner class with different planning method implementations
    """

    @classmethod
    def _state_key(cls, state):
        """
            Returns the logical part of a state so it can be stored in sets and dictionaries.
        """
        return (
            state["toaster_has_power"],
            state["toaster_is_on"],
            state["bread_location"],
            state["bread_state"],
        )

    @classmethod
    def random_search(cls, start_state):
        """
            Implementation of random search.

            returns (path, step_count) where path is a list of actions to the goal and step_count is the number of states extended
        """

        open_list = [(start_state,[])] # this is a list of state,path. The path of the start state is empty.
        start_state["path"]  = [] # small hack: we add paths to the state in order to remember the path we travelled.
        step_count = 0
        
        while len(open_list) > 0:
            state, path = random.choice(open_list)
            step_count+= 1

            for action in Planning_Problem.actions:
                next_state = Planning_Problem.state_transition(state,action)
                next_path = path + [action]

                if Planning_Problem.goal(next_state):
                    return next_path, step_count
                else:
                    open_list.append((next_state,next_path))

        return None, step_count
    

    @classmethod
    def breadth_first_search(cls, start_state):
        """
            Implementation of Breadth First Search

            returns (path, step_count) where path is a list of actions to the goal and step_count is the number of states extended
        """
        step_count = 0

        if Planning_Problem.goal(start_state):
            return [], step_count

        open_list = deque([(start_state, [])])
        visited = {cls._state_key(start_state)}

        while len(open_list) > 0:
            state, path = open_list.popleft()
            step_count += 1

            for action in Planning_Problem.actions:
                next_state = Planning_Problem.state_transition(state, action)
                next_key = cls._state_key(next_state)

                if next_key in visited:
                    continue

                next_path = path + [action]

                if Planning_Problem.goal(next_state):
                    return next_path, step_count

                visited.add(next_key)
                open_list.append((next_state, next_path))

        return None, step_count
    

    @classmethod
    def shortest_toast_time_search(cls, start_state):
        """
            Implementation of a search algorithm that also optimized for the time it takes to toast a slice of bread.
            This time is measured within the state in attribute ["time"]

            returns (path, step_count) where path is a list of actions to the goal and step_count is the number of states extended
        """
        step_count = 0

        if Planning_Problem.goal(start_state):
            return [], step_count

        tie_breaker = count()
        start_key = cls._state_key(start_state)
        best_time = {start_key: start_state["time"]}
        open_list = [(start_state["time"], next(tie_breaker), start_state, [])]

        while len(open_list) > 0:
            current_time, _, state, path = heapq.heappop(open_list)
            state_key = cls._state_key(state)

            if current_time > best_time[state_key]:
                continue

            step_count += 1

            if Planning_Problem.goal(state):
                return path, step_count

            for action in Planning_Problem.actions:
                next_state = Planning_Problem.state_transition(state, action)
                next_key = cls._state_key(next_state)
                next_time = next_state["time"]

                if next_time < best_time.get(next_key, float("inf")):
                    best_time[next_key] = next_time
                    next_path = path + [action]
                    heapq.heappush(open_list, (next_time, next(tie_breaker), next_state, next_path))

        return None, step_count
