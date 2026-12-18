import test from 'node:test';
import assert from 'node:assert/strict';
import { compilationRanges, shotsToEvents, validateEvents } from '../web/detection.js';

test('keeps classifier groundstrokes and excludes serves, with the chosen padding', () => {
  const result = {duration: 10, events: [
    {id: 1, time: .5, stroke: 'forehand', score: .99, start: 0, end: 1.4},
    {id: 2, time: 4, stroke: 'serve', score: .97, start: 2.8, end: 4.9},
    {id: 3, time: 9.6, stroke: 'backhand', score: .96, start: 8.4, end: 10}]};
  const events = shotsToEvents(result, {before: 2, after: 1});
  assert.deepEqual(events.map(e => [e.stroke, e.include, e.start, e.end]),
    [['forehand', true, 0, 1.5], ['unknown', false, 2, 5], ['backhand', true, 7.6, 10]]);
  assert.equal(events[1].reason, 'Tennis Shot Classifier: serve');
  assert.deepEqual(validateEvents(events, 10).map(e => e.id), [1, 2, 3]);
  assert.deepEqual(shotsToEvents({duration: 3, events: []}), []);
});

test('merges overlapping excerpts and filters excluded and other categories', () => {
  const events = [[3, 5, 'forehand', true], [1, 4, 'forehand', true], [7, 8, 'backhand', true], [9, 10, 'forehand', false]].map(([start, end, stroke, include]) => ({ start, end, stroke, include }));
  assert.deepEqual(compilationRanges(events, 'forehand'), [[1, 5]]);
  assert.deepEqual(compilationRanges(events, 'backhand'), [[7, 8]]);
  assert.deepEqual(compilationRanges([], 'forehand'), []);
});
test('validates edits before export, including non-finite values and invalid ranges', () => {
  const good = { start: 0, end: 2, stroke: 'forehand', include: true };
  assert.equal(validateEvents([good], 4)[0].id, 1);
  for (const patch of [{ start: NaN }, { end: Infinity }, { start: -1 }, { end: 5 }, { end: 0 }, { stroke: 'serve' }, { include: 'false' }]) assert.throws(() => validateEvents([{ ...good, ...patch }], 4));
  assert.throws(() => validateEvents({}, 4));
});
