manifest {
    apiVersion = 2,
    name = "Oak Start Chopper",
    version = "1.0",
    author = "Woodcraft",
    description = "Chop oak trees around the starting tile and bank at the nearest bank.",
    category = "Gathering",
    tags = { "woodcutting", "oak", "banking" },
    settings = {
        radius = { type = "number", default = 10, min = 4, max = 32, label = "Search radius" },
        buyAxe = { type = "boolean", default = true, label = "Buy missing axe" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local wc = api.stat("woodcutting")
        if wc ~= nil then
            api.log("Starting oak woodcutting at level", wc.base)
        end
        local outcome = api.gather.run({
            skill = "Woodcutting",
            woodcuttingResources = { "oak" },
            location = "Start",
            radius = api.settings.num("radius", 10),
            disposition = "Bank",
            bank = "Nearest",
            buyTools = api.settings.bool("buyAxe", true),
        })
        if outcome.kind == "done" and outcome.value ~= nil then
            local ended = outcome.value
            if ended.counts ~= nil then
                api.log("Chopper ended:", ended["end"], "deposited:", ended.counts.deposited, "xp:", ended.counts.xp)
            else
                api.log("Chopper ended:", ended["end"], ended.reason)
            end
        else
            api.log("Gatherer did not complete:", outcome.kind, outcome.reason)
        end
        api.stop("Oak session complete")
    end,
    onStop = function(reason: string)
        api.log("Oak Start Chopper stopped:", reason)
    end,
}
