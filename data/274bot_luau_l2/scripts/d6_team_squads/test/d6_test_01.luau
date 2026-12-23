--!nonstrict
manifest {
    apiVersion = 2,
    name = "Trio Gather-Point Check-In",
    version = "1.0.0",
    author = "274bot",
    description = "Assembles a trio on offset tiles, broadcasts arrival energy, and leaves cleanly.",
    category = "Team",
    tags = { "team", "trio", "staging" },
    settings = {},
    capabilities = {},
}

local TRIO = { "alice", "bob", "carol" }

return {
    tick = function(api: Api)
        local seat = api.team.join(TRIO)
        if not seat then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team state missing")
        end

        local moved = api.walk.to(3222 + st.role, 3218, 0)
        if moved.failed then
            api.stop("gather walk failed")
        end

        api.team.signal("arrived", {
            arrived = true,
            energy = api.status.runEnergy(),
        }, { scope = "member" })
        api.wait()

        local phase = api.team.get("phase", "team")
        api.log(
            "trio checked in",
            "role=" .. tostring(st.role) .. "/" .. tostring(st.size),
            "leader=" .. tostring(st.leader),
            "isLeader=" .. tostring(st.isLeader),
            "phase=" .. tostring(phase)
        )

        api.team.signal("arrived", nil)
        api.wait()
        api.stop("trio check-in complete")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
