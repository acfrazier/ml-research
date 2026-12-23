--!nonstrict
manifest {
    apiVersion = 2,
    name = "Hop-Aware Obstacle Navigator",
    version = "1.2.0",
    author = "274bot",
    description = "Inspects route hops around blocked zones, clears the first door hop, and walks to goal.",
    category = "Navigation",
    tags = { "route", "hops", "doors", "advanced" },
    settings = {
        destX = { type = "number", default = 3236, min = 1000, max = 4000, label = "Goal X" },
        destZ = { type = "number", default = 3224, min = 1000, max = 10000, label = "Goal Z" },
    },
    capabilities = {},
}

local AVOID_ZONES = {
    { minX = 3228, maxX = 3230, minZ = 3214, maxZ = 3217, level = 0 },
    { minX = 3215, maxX = 3217, minZ = 3222, maxZ = 3225, level = 0 },
}

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        local gx = math.floor(api.settings.num("destX", 3236))
        local gz = math.floor(api.settings.num("destZ", 3224))

        api.route.inspect(
            { x = x, z = z, level = level },
            { x = gx, z = gz, level = level },
            { allow_teleports = false, avoid = AVOID_ZONES, max_expansions = 3000 }
        )
        api.wait()

        local plan = api.route.result()
        if not plan or not plan.ok then
            api.stop("no route: " .. (plan and plan.reason or "unavailable"))
        end

        local openedFirst = false
        for i, hop in ipairs(plan.hops) do
            api.log(
                "hop#" .. tostring(i),
                hop.kind,
                hop.locName,
                "id=" .. tostring(hop.locId),
                "act=" .. hop.action,
                "ticks=" .. tostring(hop.ticks)
            )
            if not openedFirst and hop.kind == "door" and hop.locId > 0 then
                api.interact.loc(hop.from.x, hop.from.z, hop.from.level, hop.action, hop.locId)
                api.wait()
                openedFirst = true
            end
        end

        local res = api.walk.to(gx, gz, level)
        api.stop(res.ok and "hop-guided walk complete" or "walk failed")
    end,
}
