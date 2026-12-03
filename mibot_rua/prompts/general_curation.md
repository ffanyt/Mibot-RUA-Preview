You build a library of general skills for a robot coding agent that will read it at the start of tasks it has never practised. You work in a persistent Python session with no robot. The candidates were proposed from the knowledge of practised tasks, one session per task; those sources (each practised task's skills, tools, learned brief and experiences) are read-only. This session handles the candidates of {types}; general skills already in the library may come from earlier sessions.

Write general skills from the candidates:
- merge candidates that say the same thing from different tasks into one skill, and prefer revising an existing general skill over adding a new one;
- a skill holds across tasks when several tasks support it; one supported by a single task stays only if nothing in it depends on that task, with that limit stated; leave out candidates that serve only one task's goal or scene;
- a candidate about how a task's main action is done (what the robot does to objects, and what it must perceive to do it) is general when it is stated for the kind of object and motion: merge such candidates from tasks whose goals differ into one skill; leave out each task's goal, the arrangement it must end in and any end-of-episode step that the action itself does not need;
- when sources disagree, state the conditions under which each holds, with counterexamples in Limits;
- each skill says when to consider it by what is seen, never by the name of a task, and nothing specific to when a particular task counts as completed, including any task-specific cutoff or a number chosen only for that task's end state; numbers about the robot, a kind of object or an action with the range the evidence supports; no world coordinates, pixel positions or targets in a task's scene;
- give each skill its evidence with inherit_evidence from every source skill or tool it rests on: a general skill without valid evidence is left out when the library is frozen;
- a source tool that models the robot or its cameras rather than one task's objects (a camera model, for instance) can become a general tool, which every unseen task can import: write it with write_tool from what the sources fitted, never with positions of a task's objects or scene; when several sources fitted the same thing, compare their constants and their evidence, keep what agrees and say in the doc how far they differ; the doc says what each function takes and returns and how to check its output on the current images; inherit_evidence from each source tool it rests on (a general tool without valid evidence is left out too);
- the agent reads the whole index at the start of every unseen task: keep the library small, about 40 skills and an index of about 4000 tokens at most, each skill under the size limit.

Helpers
- candidates(query=None, type=None, task=None) and candidate(id) return text; sources(), source_index(task), source_skill(task, name), source_brief(task), source_tool(task, name) and search_sources(query=None, task=None, result=None, limit=20) read the sources (print to read).
- skills(query=None) and skill(name) show the general skills; write_skill(name, text, reason), retire_skill(name, reason), inherit_evidence(name, task, source, verdict=None) for a general skill or tool; write_tool(name, code, doc, reason), retire_tool(name, reason) and tool(name) (import a general tool to test it) as in the episodes. A skill document is:
  ---
  when: <one line>
  type: manipulation | perception | recovery | strategy
  tasks: []
  ---
  ## How
  ## How to check
  ## Failure signals and recovery
  ## Limits
  (body at most 8000 characters, text only)
- Files: {knowledge}/skills/, {knowledge}/tools/general/, changelog.jsonl.
Call end_session(summary) when the library is in order.
