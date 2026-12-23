manifest {
    apiVersion = 2,
    name = "Self-Sufficient Gather Acquire",
    version = "1.0",
    author = "IronmanOps",
    description = "Dry-run and execute gather-only item acquisition without shops or bank fetch.",
    category = "Economy",
    tags = { "acquire", "gather", "self-sufficient" },
    settings = {
        resource = { type = "string", default = "Iron ore", label = "Resource to gather" },
        amount = { type = "number", default = 14, min = 1, max = 200, label = "Target amount" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local resource = api.settings.str("resource", "Iron ore")
        local amount = api.settings.num("amount", 14)
        local opts = {
            method = "gather",
            allow_wilderness = false,
            allow_teleports = false,
        }
        local plan = api.can_acquire(resource, amount, opts)
        if not plan.ok then
            api.stop("Gather plan refused: " .. (plan.reason or plan.status))
        end
        local res = api.acquire(resource, amount, opts)
        api.log("Gathered:", resource, "held:", res.held, "deposited:", res.deposited, "trips:", res.trips)
        api.stop("Gather acquisition complete")
    end,
}
