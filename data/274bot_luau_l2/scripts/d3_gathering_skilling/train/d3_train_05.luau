manifest {
    apiVersion = 2,
    name = "Range Salmon Cooker",
    version = "1.0",
    author = "HearthBot",
    description = "Cook carried raw fish on the nearest scene Range.",
    category = "Skilling",
    tags = { "cooking", "range", "skilling" },
    settings = {
        rawFood = { type = "string", default = "Raw salmon", label = "Raw food" },
        cycles = { type = "number", default = 2, min = 1, max = 28, label = "Cook actions" },
    },
    capabilities = {},
}

local attempts = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local cookStat = api.stat("cooking")
        if api.status.animating() then
            api.wait()
            return
        end
        local rawFood = api.settings.str("rawFood", "Raw salmon")
        local maxCycles = api.settings.num("cycles", 2)
        if attempts >= maxCycles then
            api.stop("Completed cooking cycles: " .. tostring(attempts))
        end
        if api.inventory.count(rawFood) == 0 then
            api.stop("Out of " .. rawFood)
        end
        local ranges = api.locs({ name = "Range", radius = 12 })
        if #ranges == 0 then
            api.stop("No Range within 12 tiles")
        end
        api.inventory.useOnLoc(rawFood, "Range")
        attempts += 1
        api.log("Cooking", rawFood, "level:", if cookStat ~= nil then cookStat.level else 0, "cycle:", attempts)
        api.wait()
    end,
    onStop = function(reason: string)
        api.log("Range Salmon Cooker finished:", reason)
    end,
}
