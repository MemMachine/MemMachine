import MemMachineClient, { MemMachineAPIError } from '@memmachine/client'

// General error handling function
function handleError(error: unknown, context?: string) {
  if (error instanceof MemMachineAPIError) {
    console.error(`[MemMachineAPIError]${context ? ' [' + context + ']' : ''}:`, error.message)
  } else {
    console.error(`[UnknownError]${context ? ' [' + context + ']' : ''}:`, error)
  }
}

export async function basic() {
  // Initialize the MemoryClient
  const client = new MemMachineClient({
    base_url: 'http://127.0.0.1:8080/api/v2' // Replace with your actual server address
  })
  const project = client.project({ org_id: 'my_org', project_id: 'my_project' })
  const memory = project.memory()

  // The project must exist before memories are added to it. A 409 means it
  // exists with another configuration, or another request is creating or
  // deleting it.
  console.log('Creating project...')
  try {
    await project.create()
    console.log('Project created.')
  } catch (error) {
    if (error instanceof MemMachineAPIError && error.message.includes('status code 409')) {
      console.log(error.message)
    } else {
      handleError(error, 'Creating project')
      return
    }
  }

  const memoriesToAdd = [
    {
      content: 'I like pizza and pasta',
      metadata: { type: 'preference', category: 'food' }
    },
    {
      content: 'I work as a software engineer',
      metadata: { type: 'fact', category: 'work' }
    }
  ]

  // Add memories
  console.log('Adding memories...')
  for (const { content, metadata } of memoriesToAdd) {
    try {
      await memory.add(content, { metadata })
      console.log('Added memory:', content)
    } catch (error) {
      handleError(error, 'Adding memory')
    }
  }

  // Search memories
  console.log('Searching memories...')
  const searchQueries = ['What do I like to eat?', 'Tell me about my work']

  for (const query of searchQueries) {
    try {
      const result = await memory.search(query)
      console.log(`Search results for "${query}":`)
      console.dir(result, { depth: null })
    } catch (error) {
      handleError(error, 'Searching memory')
    }
  }

  // Get episodic memory count
  const episodicCount = await project.getEpisodicCount()
  console.log(`Episodic memory count: ${episodicCount}`)

  // List projects in this organization
  const projects = await client.getProjects('my_org')
  console.log('Projects in my_org:')
  console.dir(projects, { depth: null })

  // Health check
  const healthCheck = await client.healthCheck()
  console.log('Health check:')
  console.dir(healthCheck, { depth: null })

  // Delete project
  await project.delete()
  console.log('Project deleted.')
}
