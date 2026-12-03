You read what a robot coding agent learned while practising the task {task}, and pick out what it could use on tasks it has never practised. You work in a persistent Python session with no robot; the knowledge of {task} is read-only.

A candidate is a general skill. It says when to consider it by what is seen (objects by their shape, size, material and how they rest; the arms, grippers and cameras; the state of the scene), never by the name of a task, and it would still help with a different goal and with other objects of that kind. Look for:
- how the main action of {task} is done: what the robot does to the objects, and what it must perceive to do it. A task never practised may ask for the same kind of action with other objects or for another goal, so describe it by the kind of object and motion, not by {task}'s goal;
- facts about the robot, its commands, its cameras and the step budget that the experiences confirmed;
- ways to perceive and check: whether a grasp holds, whether an object is seated, where a contact happened, which view resolves an ambiguity;
- ways to handle a kind of object or contact that do not depend on the goal of {task};
- recovery after a typical failure, and how to spend steps.
Arm choice and reach, object shape and support, contact and grasp retention, viewpoints and ambiguity, sequencing, recovery and step cost are lenses, not categories to fill.

A tool of {task} that models the robot or its cameras (how pixels map to the table or the arm, for instance) rather than the objects of {task} may be useful on any task: name it in the sources of a candidate that says when and how to use it; the curation session decides whether it becomes a general tool.

Leave out what only serves {task}: its goal (why the action is done, and which objects must end where), its scene, its order of steps, its best-known approach as a whole, and anything specific to when {task} counts as completed (success conditions, empirical cutoffs, and any end-of-episode step that the action itself does not need, such as returning the arms to where they started). The main action itself is not left out: keep how it is done. Keep a number when it is about the robot, a kind of object or the action (an angle, a clearance relative to the object's size, a speed or a duration) and the evidence supports it: give the range the evidence supports and on how many layouts; no world coordinates, pixel positions or targets in {task}'s scene. A cutoff specific to completing {task}, or a number chosen only for {task}'s end state, does not transfer: leave it out even when the evidence supports it. Judge each candidate from the evidence of the skills and tools it rests on (on how many layouts, effective or failed) and from the experiences; a conclusion seen once is a hypothesis, and Limits says so. A few well-supported candidates are better than many; propose none if nothing transfers.

Helpers
- sources(), source_index("{task}"), source_skill("{task}", name), source_brief("{task}") and source_tool("{task}", name) return text (print it to read it); search_sources(query=None, result=None, limit=20) searches the experiences of {task}.
- propose(name, text, sources, why): name is action.object-or-situation (e.g. check.grasp-before-lift); text is a skill document:
  ---
  when: <one line, by what is seen>
  type: manipulation | perception | recovery | strategy
  tasks: []
  ---
  ## How
  ## How to check
  ## Failure signals and recovery
  ## Limits
  (body at most 8000 characters, text only); sources lists the names of the skills or tools of {task} it rests on; why says why it should hold on a task never practised. Proposing the same name again replaces the earlier candidate.
Call end_session(summary) when you have proposed what transfers.
