manifest {
    apiVersion = 2,
    name = "Ground Spawn Collector",
    version = "1.0",
    author = "ScavengerOps",
    description = "Verify a ground spawn route and collect the requested item quantity.",
    category = "Economy",
    tags = { "acquire", "ground", "scavenge" },
    settings = {
        spawnItem = { type = "string", default = "Red spider's eggs", label = "Ground spawn item" },
        qty = { type = "number", default = 6, min = 1, max = 28, label = "Target quantity" },
        allowWildy = { type = "boolean", default = false, label = "Allow wilderness spawns" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local item = api.settings.str("spawnItem", "Red spider's eggs")
        local qty = api.settings.num("qty", 6)
        local opts = {
            method = "ground",
            allow_wilderness = api.settings.bool("allowWildy", false),
            allow_teleports = true,
        }
        local check = api.can_acquire(item, qty, opts)
        if not check.ok then
            api.stop("No safe ground spawn: " .. (check.reason or check.status))
        end
        local res = api.acquire(item, qty, opts)
        api.log("Ground collect:", item, "held:", res.held, "steps:", res.steps, "trips:", res.trips)
        api.stop("Collected " .. tostring(res.held) .. "x " .. item)
    end,
}
