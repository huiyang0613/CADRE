"""Course-local reward outputs; shared definitions remain untouched.

Each declared (data-defined) course context names its potential terms; a course-local
alias `course_<course>_<diagnostic>`, when present, is the signal that course reads.
"""
from __future__ import annotations


def declared(course):
    from .curriculum_spec import DATA_ADAPTER
    if course.get('course_adapter') != DATA_ADAPTER:
        raise ValueError('CADRE course contexts are data-defined')
    return True


def course_alias(course, name):
    """Course-local diagnostic name for a declared course context."""
    return f"course_{course['course']}_{name}"


def declared_diagnostics(course):
    return [s['name'] for s in course['course_potentials'][course['course']] if s['source'] == 'diagnostic']


def active_roots(program, course):
    declared(course)
    if course['full_task']:
        return {'score': program['outputs']['score']}
    diagnostics = program.get('diagnostics', {})
    # A course-local alias, when present, is the signal its potential reads.
    return {name: diagnostics.get(course_alias(course, name), diagnostics.get(name))
            for name in declared_diagnostics(course) if name in diagnostics}


def allowed_aliases(course):
    declared(course)
    return set() if course['full_task'] else {course_alias(course, name) for name in declared_diagnostics(course)}


def shaping_diagnostics(course):
    """Diagnostics read by any course potential; editable as shaping."""
    declared(course)
    return {s['name'] for sources in course['course_potentials'].values()
            for s in sources if s['source'] == 'diagnostic'}


def other_courses(course):
    """(name, context) of every other course, for locality checks."""
    declared(course)
    return [(name, {**course, 'course': name, 'course_index': i, 'full_task': name == 'full_task'})
            for i, name in enumerate(course['course_potentials']) if name != course['course']]


def check_locality(parent, candidate, course):
    """Exact expanded signals for all other courses, including shared helpers."""
    from cadre.feedback.program import programs
    from .multilevel_feedback import _expand
    old, new = programs(parent), programs(candidate)
    for template, row in old.items():
        before, after = row['program'], new[template]['program']
        for name, context in other_courses(course):
            a = _expand(active_roots(before, context), before['definitions'])
            b = _expand(active_roots(after, context), after['definitions'])
            if a != b:
                raise ValueError('Course-local redesign changed another course: ' + name)
    return {'status': 'passed', 'editable_course': course['course'],
            'other_course_signals': 'exact expanded-expression equality'}
