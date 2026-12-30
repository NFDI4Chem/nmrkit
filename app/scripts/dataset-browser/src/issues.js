export const ISSUES = 'issues'; // the address of the page with all reports

/** The reports of all people in one list, the newest first. */
export const listed = ({ people }) =>
    Object.entries(people)
        .flatMap(([person, issues]) => Object.entries(issues).map(([id, issue]) => ({ ...issue, id, person })))
        .sort((a, b) => b.at.localeCompare(a.at));
