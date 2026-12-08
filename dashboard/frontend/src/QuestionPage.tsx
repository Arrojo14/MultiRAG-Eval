import { runUrl, useFetch } from './api'
import { ArmAnswerCard } from './ArmAnswerCard'
import { sortArms } from './arms'
import type { QuestionDetail } from './types'

/** The drill-down page of one question. */
export function QuestionPage({ runId, questionId }: { runId: string; questionId: string }) {
  const url = runUrl(`/api/questions/${encodeURIComponent(questionId)}`, runId)
  const { data, error } = useFetch<QuestionDetail>(url)
  return (
    <>
      <a className="back" href="#/">Back to the comparison</a>
      {error && <p className="error">Could not load the question: {error}</p>}
      {data && (
        <>
          <section className="golden">
            <h2>{data.question}</h2>
            <h3>Golden answer</h3>
            <p>{data.golden_answer}</p>
            <h3>Gold pages (zero-based page index)</h3>
            <p>{data.gold_pages.map(([doc, page]) => `${doc} page ${page}`).join('; ')}</p>
          </section>
          {sortArms(Object.keys(data.arms)).map((arm) => (
            <ArmAnswerCard key={arm} arm={arm} detail={data.arms[arm]} />
          ))}
        </>
      )}
    </>
  )
}
