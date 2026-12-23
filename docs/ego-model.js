// Join logged inferences by exact episode intervals. A retry row carries IDs instead.
(function (root) {
  'use strict';
  function build(record) {
    const {motions, subtasks, inference, frames} = record;
    const taskLogs = new Set(['subtask','verify_goal','review_goal']);
    function join(span, isTask) {
      return inference.filter(e => {
        if (e.stage === 'retry_motion') return !isTask && e.ids.includes(span.id);
        return taskLogs.has(e.stage) === isTask && e.frames[0] === span.start &&
          e.frames[e.frames.length - 1] === span.end;
      });
    }
    const tasks = subtasks.map((s,i) => ({
      ...s, i, calls:join(s,true), proposal:s.proposal || s,
      image:record.goals.find(g => g.subtask_id === s.id).images.cam_aux_0
    }));
    const windows = motions.map((m,i) => {
      const calls = join(m,false);
      const proposals = calls.filter(c=>c.stage === 'motion');
      const task = tasks.find(s=>s.id===m.subtask_id);
      return {...m, i, task, calls, proposal:proposals[proposals.length-1].result,
        retries:proposals.length-1, description:m.semantic?.description};
    });
    const track = record.tracking.cam_aux_0.tracks[0];
    const maskAt = new Map(track.observations.map(o=>[o.frame,o]));
    const at = frame => windows.find(m=>m.start<=frame && frame<m.end) ||
      (frame===frames-1 ? windows[windows.length-1] : undefined);
    return {tasks, windows, track, maskAt, at};
  }
  root.egoTimeline = build;
})(globalThis);
